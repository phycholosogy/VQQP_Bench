from flask import Flask, request, jsonify
from typing import List
import torch
import torch.nn.functional as F
import json
import pickle
import os
import base64
import tempfile
from PIL import Image
from io import BytesIO
from transformers import AutoTokenizer, AutoModel, AutoImageProcessor

app = Flask(__name__)


class NomicEmbedding:
    """Nomic embedding model for text and vision"""
    
    def __init__(self, device, batch_size=32):
        """
        Initialize Nomic embedding models
        Args:
            device: Computing device (cuda/cpu)
            batch_size: Batch size for processing
        """
        self.device = device
        self.batch_size = batch_size

        print("Loading Nomic models...")
        self.tokenizer = AutoTokenizer.from_pretrained('nomic-ai/nomic-embed-text-v1.5')
        self.text_model = AutoModel.from_pretrained('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True).to(device)
        self.text_model.eval()
        self.processor = AutoImageProcessor.from_pretrained("nomic-ai/nomic-embed-vision-v1.5")
        self.vision_model = AutoModel.from_pretrained("nomic-ai/nomic-embed-vision-v1.5", trust_remote_code=True).to(
            device)
        self.vision_model.eval()
        print("Models loaded successfully")

    def mean_pooling(self, model_output, attention_mask):
        """
        Apply mean pooling to token embeddings
        Args:
            model_output: Model output containing token embeddings
            attention_mask: Attention mask for tokens
        Returns:
            Mean-pooled embeddings
        """
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def get_image_embedding(self, image_paths):
        """
        Get image embeddings from image paths
        Args:
            image_paths: List of image file paths
        Returns:
            Normalized image embeddings on CPU
        """
        images = [Image.open(path).convert("RGBA") for path in image_paths]
        inputs = self.processor(images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_emb = self.vision_model(**inputs).last_hidden_state
            # Use [CLS] token embedding and normalize
            img_embeddings = F.normalize(img_emb[:, 0], p=2, dim=1).to('cpu')
        del img_emb, inputs, images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return img_embeddings


class ClipEmbedding:
    """CLIP embedding model for text and vision"""
    
    def __init__(self, device, batch_size=32):
        """
        Initialize CLIP embedding model
        Args:
            device: Computing device (cuda/cpu)
            batch_size: Batch size for processing
        """
        self.device = device
        self.batch_size = batch_size
        from lavis.models import load_model_and_preprocess
        self.model, self.vis_processors, self.txt_processors = load_model_and_preprocess(
            name="clip_feature_extractor",  # albef_feature_extractor blip_feature_extractor
            model_type="ViT-B-32",
            is_eval=True,
            device=device
        )

    def get_text_embedding(self, sentences):
        """
        Get text embeddings from sentences
        Args:
            sentences: List of text sentences
        Returns:
            Normalized text embeddings on CPU
        """
        # sentences = [sentence[:1000] for sentence in sentences]
        with torch.no_grad():
            text_embeddings = self.model.extract_features({"text_input": sentences})
            text_embeddings = F.normalize(text_embeddings, p=2, dim=1).to('cpu')
        return text_embeddings

    def get_text_embedding_batches(self, sentences):
        """
        Get text embeddings in batches
        Args:
            sentences: List of text sentences
        Returns:
            Concatenated normalized text embeddings on CPU
        """
        all_embeddings = []
        for i in range(0, len(sentences), self.batch_size):
            batch_sentences = sentences[i:i + self.batch_size]
            text_embeddings = self.get_text_embedding(batch_sentences)
            all_embeddings.append(text_embeddings)

            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.cat(all_embeddings, dim=0)

    def get_image_embedding(self, image_paths):
        """
        Get image embeddings from image paths
        Args:
            image_paths: List of image file paths
        Returns:
            Normalized image embeddings on CPU
        """
        images = [Image.open(path).convert("RGBA") for path in image_paths]
        # Process images under no_grad and send to GPU
        with torch.no_grad():
            processed_images_list = []
            for image in images:
                img_tensor = self.vis_processors["eval"](image)
                processed_images_list.append(img_tensor)
            # Batch stack and move to GPU
            processed_images = torch.stack(processed_images_list, dim=0).to(self.device)
            # Inference
            img_embeddings = self.model.extract_features({"image": processed_images})
            # Normalize and move to CPU
            img_embeddings = F.normalize(img_embeddings, p=2, dim=1).to('cpu')
        # Clear GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Explicitly release
        del processed_images
        return img_embeddings


class RetrievalService:
    """Independent retrieval service"""

    def __init__(self, dataset_path, embedding_dir, device='cuda', batch_size=32, name: str='nomic'):
        """
        Initialize retrieval service
        Args:
            dataset_path: Path to dataset JSON file, e.g., "infoseek.json"
            embedding_dir: Directory for storing text embeddings, e.g., "./embedding/text/nomic/"
            device: Computing device
            batch_size: Batch size
        """
        self.device = device
        self.embedding_dir = embedding_dir
        if name == 'nomic':
            self.embedding_model = NomicEmbedding(device=device, batch_size=batch_size)
        else:
            self.embedding_model = ClipEmbedding(device=device, batch_size=batch_size)
        # Load dataset
        print(f"Loading dataset from {dataset_path}...")
        with open(dataset_path, 'r', encoding='utf-8') as f:
            self.all_items = json.load(f)
        print(f"Dataset loaded: {len(self.all_items)} items")

    def retrieve(self, image_path: str, top_k: int = 5) -> List[str]:
        """
        Perform retrieval
        Args:
            image_path: Query image path
            top_k: Return top-k results
        Returns:
            List of retrieved captions
        """
        try:
            # Extract index from image path (assuming path format is .../idx/xxx.jpg)
            idx = int(image_path.split("/")[-2])

            # Get image embedding
            img_embeddings = self.embedding_model.get_image_embedding([image_path])

            # Load corresponding text embeddings
            embedding_file = os.path.join(self.embedding_dir, str(idx)) + '.pkl'
            with open(embedding_file, 'rb') as f:
                txt_embeddings = pickle.load(f)

            # Calculate similarity using dot product
            result = torch.matmul(img_embeddings, txt_embeddings.T)[0]
            sorted_indices = torch.argsort(result, descending=True).cpu()

            # Get top-k indices
            retrieve_idx = sorted_indices[:top_k].tolist()

            # Get corresponding context and format as title + text
            all_context = self.all_items[idx]['all_context']
            return_con = [f"title: {all_context[i]['title']}\ntext: {all_context[i]['text']}"
                          for i in retrieve_idx]

            return return_con

        except Exception as e:
            print(f"Error during retrieval: {e}")
            import traceback
            traceback.print_exc()
            return []


# Global retriever instance
retriever = None


@app.route('/retrieve', methods=['POST'])
def retrieve():
    """Retrieval API endpoint"""
    try:
        data = request.json

        # Process image: can be a path or base64
        if 'image_path' in data:
            image_path = data['image_path']
        elif 'image' in data:
            # If base64 image is provided, save as temporary file
            img_base64 = data['image']
            img_data = base64.b64decode(img_base64)
            img = Image.open(BytesIO(img_data))

            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
            img.save(temp_file.name)
            image_path = temp_file.name
        else:
            return jsonify({'error': 'Either image_path or image is required'}), 400

        top_k = data.get('top_k', 5)

        results = retriever.retrieve(image_path, top_k)

        # If temporary file, delete it
        if 'image' in data:
            os.unlink(image_path)

        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })

    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})


if __name__ == '__main__':
    # Currently only supports Image->Text paradigm
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=5000, help='Service port')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Service host')
    parser.add_argument('--dataset', type=str, required=True, help='Dataset JSON path')
    parser.add_argument('--embedding_dir', type=str, required=True, help='Text embedding directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    args = parser.parse_args()

    # Initialize global retriever
    print("Initializing retrieval service...")
    retriever = RetrievalService(
        dataset_path=args.dataset,
        embedding_dir=args.embedding_dir,
        device=args.device,
        batch_size=args.batch_size
    )
    print("Retrieval service initialized successfully")

    print(f"Starting retrieval service on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)

"""
conda activate qwen
clear

python retrieval_service.py \
    --port 5000 \
    --dataset infoseek.json \
    --embedding_dir ./embedding/infoseek/text/nomic/ \
    --device cuda \
    --batch_size 32
"""
