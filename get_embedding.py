import torch
import torch.nn.functional as F
import json
import pickle
from tqdm import tqdm
import gc
import os
import argparse
from PIL import Image


class Embedding:
    """Base class for embedding models"""
    def __init__(self, device, batch_size=32):
        self.device = device
        self.batch_size = batch_size


class NomicEmbedding(Embedding):
    """Nomic embedding model for text and image encoding"""
    def __init__(self, device, batch_size=32):
        super().__init__(device, batch_size)
        from transformers import AutoTokenizer, AutoModel, AutoImageProcessor
        self.tokenizer = AutoTokenizer.from_pretrained('nomic-ai/nomic-embed-text-v1.5')
        self.text_model = AutoModel.from_pretrained('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True).to(device)
        self.text_model.eval()
        self.processor = AutoImageProcessor.from_pretrained("nomic-ai/nomic-embed-vision-v1.5")
        self.vision_model = AutoModel.from_pretrained("nomic-ai/nomic-embed-vision-v1.5", trust_remote_code=True).to(device)

    def mean_pooling(self, model_output, attention_mask):
        """Apply mean pooling to token embeddings using attention mask"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def get_text_embedding(self, sentences):
        sentences = ["search_query: " + sentence if sentence[:14] != "search_query: " else sentence for sentence in
                     sentences]

        # Encode input
        encoded_input = self.tokenizer(sentences, padding=True, truncation=True, return_tensors='pt').to(self.device)
        # Forward propagation
        with torch.no_grad():
            model_output = self.text_model(**encoded_input)
        # Calculate embedding
        text_embeddings = self.mean_pooling(model_output, encoded_input['attention_mask'])
        text_embeddings = F.layer_norm(text_embeddings, normalized_shape=(text_embeddings.shape[1],))
        text_embeddings = F.normalize(text_embeddings, p=2, dim=1).to('cpu')
        return text_embeddings

    def get_text_embedding_batches(self, sentences):
        sentences = ["search_query: " + sentence if sentence[:14] != "search_query: " else sentence for sentence in sentences]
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
        images = [Image.open(path).convert("RGBA") for path in image_paths]
        inputs = self.processor(images, return_tensors="pt").to(self.device)
        # Use no_grad to avoid retaining computation graph
        with torch.no_grad():
            img_emb = self.vision_model(**inputs).last_hidden_state
            img_embeddings = F.normalize(img_emb[:, 0], p=2, dim=1).to('cpu')
        # Immediately clear intermediate variables on GPU
        del img_emb, inputs
        del images
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return img_embeddings

    def get_image_embedding_batches(self, image_paths):
        all_embeddings = []
        for i in tqdm(range(0, len(image_paths), self.batch_size)):
            batch_paths = image_paths[i:i + self.batch_size]
            img_embeddings = self.get_image_embedding(batch_paths)
            all_embeddings.append(img_embeddings)
            # Clear GPU memory
            del img_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.cat(all_embeddings, dim=0)


class GmeEmbedding(Embedding):
    """GME embedding model supporting text, image, and fusion encoding"""
    def __init__(self, device, batch_size=32):
        super().__init__(device, batch_size)
        from transformers import AutoModel
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.gme = AutoModel.from_pretrained("Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", torch_dtype="float16", trust_remote_code=True).to(device)

    def get_text_embedding(self, sentences):
        # with torch.no_grad:
        return self.gme.get_text_embeddings(texts=sentences)

    def get_text_embedding_batches(self, sentences):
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
        images = [Image.open(path) for path in image_paths]
        image_embeddings = self.gme.get_image_embeddings(images=images)
        # Ensure embeddings are on CPU to avoid GPU memory accumulation
        if isinstance(image_embeddings, torch.Tensor) and image_embeddings.is_cuda:
            image_embeddings = image_embeddings.to('cpu')
        # Clear intermediate variables
        del images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return image_embeddings

    def get_image_embedding_batches(self, image_paths):
        all_embeddings = []
        for i in tqdm(range(0, len(image_paths), self.batch_size)):
            batch_paths = image_paths[i:i + self.batch_size]
            img_embeddings = self.get_image_embedding(batch_paths)
            all_embeddings.append(img_embeddings)
            # Clear GPU memory after each batch
            del img_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.cat(all_embeddings, dim=0)

    def get_fusion_embedding(self, sentences, image_paths):
        images = [Image.open(path) for path in image_paths]
        fusion_embedding = self.gme.get_fused_embeddings(texts=sentences, images=images)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return fusion_embedding

    def get_fusion_embedding_batches(self, sentences, image_paths):
        all_embeddings = []
        for i in tqdm(range(0, len(image_paths), self.batch_size)):
            batch_sentences = sentences[i:i + self.batch_size]
            batch_images = image_paths[i:i + self.batch_size]
            fusion_embeddings = self.get_fusion_embedding(batch_sentences, batch_images)
            all_embeddings.append(fusion_embeddings)

        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return torch.cat(all_embeddings, dim=0)


class ClipEmbedding(Embedding):
    """CLIP embedding model for text and image encoding"""
    def __init__(self, device, batch_size=32):
        super().__init__(device, batch_size)
        from transformers import CLIPProcessor, CLIPModel
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def get_text_embedding(self, sentences):
        # sentences = [sentence[:1000] for sentence in sentences]
        with torch.no_grad():
            text_inputs = self.processor(text=sentences, return_tensors="pt", padding=True, truncation=True).to(self.device)
            text_embeddings = self.model.get_text_features(**text_inputs)
            text_embeddings = text_embeddings / text_embeddings.norm(p=2, dim=-1, keepdim=True)
        return text_embeddings.to('cpu')

    def get_text_embedding_batches(self, sentences):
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
        images = [Image.open(path).convert("RGBA") for path in image_paths]
        # Process images under no_grad and send to GPU
        with torch.no_grad():
            image_inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            image_features = self.model.get_image_features(**image_inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        img_embeddings = image_features.to('cpu')
        # Clear GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Explicitly release
        del image_features
        return img_embeddings

    def get_image_embedding_batches(self, image_paths):
        all_embeddings = []
        for i in tqdm(range(0, len(image_paths), self.batch_size)):
            batch_paths = image_paths[i:i + self.batch_size]
            image_embeddings = self.get_image_embedding(batch_paths)
            all_embeddings.append(image_embeddings)
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.cat(all_embeddings, dim=0)


class BlipCaption:
    """BLIP model for generating image captions"""
    def __init__(self, device):
        self.device = device
        from lavis.models import load_model_and_preprocess
        self.model, self.vis_processors, _ = load_model_and_preprocess(name="blip2_t5", model_type="pretrain_flant5xl",
                                                                       is_eval=True, device=device)

    def get_caption(self, img_path):
        raw_image = Image.open(img_path).convert("RGB")
        image = self.vis_processors["eval"](raw_image).unsqueeze(0).to(device)
        ans = self.model.generate({"image": image, "prompt": "Caption this image"})[0]  # Caption this image
        return ans


def jsonl_generator(filename):
    """Generator-based reading, memory-friendly"""
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # Skip lines with parsing errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True)
    # Optional: viquae and infoseek
    parser.add_argument('--mode', type=str, required=True)
    # Mode options: encode_text (build text library embedding), image2text (perform image-to-text retrieval), 
    # caption_image (use caption model to get image caption), text2text (use caption to retrieve text), 
    # encode_image (build image library)
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--image_path', type=str, default=None)
    # Image storage path, None means default value
    args = parser.parse_args()
    # Determine which images to perform retrieval on, directly modify this list
    # The reason for not passing as parameter is that passing list as parameter is cumbersome
    # Basic operations: ori, rot, flip, lum, blur, gauss, crop, expand, over, water, real;
    # Can add prefix: reverse_ (perfect tool call), processed_ (pipeline calls tool), sft_ (trained model calls tool)
    all_operations = ['ori', "rot", "flip", "lum", "blur", "gauss", "crop", "expand", "over", "water", "real",
                      "reverse_rot", "reverse_flip", "reverse_lum", "reverse_blur", "reverse_gauss", "reverse_crop",
                      "reverse_expand", "reverse_over", "reverse_water", "reverse_real"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = args.model_name
    mode = args.mode
    dataset_name = args.dataset_name
    batch_size = args.batch_size
    k = args.k
    # Default image storage location: ./image/{dataset_name}/{i}/{op}.jpg
    # If you set a different folder, remember to modify the image storage location
    # Images must be in {i} folder, named as {op}.jpg
    image_path = f"./image/{dataset_name}" if args.image_path is None else args.image_path

    # Select the corresponding Embedding model
    # nomic and clip can encode image and text; gme can encode image, text, and image+text; blip is used to generate image captions
    if model_name == "nomic":
        embedding_model = NomicEmbedding(device=device, batch_size=batch_size)
    elif model_name == "gme":
        embedding_model = GmeEmbedding(device=device, batch_size=batch_size)
    elif model_name == "clip":
        embedding_model = ClipEmbedding(device=device, batch_size=batch_size)
    elif model_name == 'blip':
        embedding_model = BlipCaption(device=device)
    else:
        raise ValueError(f"Not Implemented: {model_name}")

    if mode == "encode_text":
        # For Image -> Text mode, since this mode accesses Text library, the stored database is Text-Embedding
        # Only works for infoseek dataset
        embedding_store_path = f"./embedding/{dataset_name}/text/{model_name}"
        os.makedirs(embedding_store_path, exist_ok=True)

        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)

        for i, item in enumerate(tqdm(all_item)):
            # Incremental update
            if os.path.exists(f'{embedding_store_path}/{i}.pkl'):
                continue
            sentences = [f"title: {ctx['title']}\ntext: {ctx['text']}" for ctx in item['all_context']]
            text_embeddings = embedding_model.get_text_embedding_batches(sentences)
            # Periodically clear memory
            if i % 10 == 0:  # Clear every 10 items
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # Save embedding
            with open(f'{embedding_store_path}/{i}.pkl', 'wb') as f:
                pickle.dump(text_embeddings, f)

    elif mode == "image2text":
        # Only works for infoseek dataset
        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)

        result_storage_path = f"./retrieval_results/{dataset_name}/{mode}"
        embedding_store_path = f"./embedding/{dataset_name}/text/{model_name}"
        os.makedirs(result_storage_path, exist_ok=True)

        if os.path.exists(f"{result_storage_path}/{model_name}.json"):
            with open(f"{result_storage_path}/{model_name}.json", "r", encoding="utf-8") as f:
                now_retrieve_info = json.load(f)
        else:
            now_retrieve_info = []

        for i, item in enumerate(tqdm(all_item)):
            while len(now_retrieve_info) <= i:
                now_retrieve_info.append({})
            all_img_path = [f"{image_path}/{i}/{op}.jpg" for op in all_operations]
            img_embeddings = embedding_model.get_image_embedding(all_img_path)

            with open(f'{embedding_store_path}/{i}.pkl', 'rb') as f:
                txt_embeddings = pickle.load(f)
            results = torch.matmul(img_embeddings, txt_embeddings.T)  # Matrix of image_count * document_count

            for result, op in zip(results, all_operations):
                all_index = item['gold_index']
                sorted_indices = torch.argsort(result, descending=True).cpu()
                rank_dict = {idx.item(): rank for rank, idx in enumerate(sorted_indices, 1)}  # Ranking starts from 1
                ranks = [rank_dict[idx] for idx in all_index]
                print(op, ranks)
                now_retrieve_info[i][op] = {
                    "ranks": ranks,
                    f"top-{k}": sorted_indices[:k].tolist()
                }

        with open(f"{result_storage_path}/{model_name}.json", 'w', encoding='utf-8') as f:
            json.dump(now_retrieve_info, f, indent=4, ensure_ascii=False)

    elif mode == "caption_image":
        # Only works for infoseek dataset, only for Image -> Caption -> Text
        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)
        # Default: store captions in image folder
        if os.path.exists(f"{image_path}/caption_{model_name}.json"):
            with open(f"{image_path}/caption_{model_name}.json", "r", encoding="utf-8") as f:
                all_captions = json.load(f)
        else:
            all_captions = []

        for i, item in enumerate(tqdm(all_item)):
            while len(all_captions) <= i:
                all_captions.append({})

            all_img_path = [f"{image_path}/{i}/{op}.jpg" for op in all_operations]
            now_captions = [embedding_model.get_caption(img_path) for img_path in all_img_path]

            for caption, op in zip(now_captions, all_operations):
                all_captions[i][op] = caption

        with open(f"{image_path}/caption_{model_name}.json", 'w', encoding='utf-8') as f:
            json.dump(all_captions, f, indent=4, ensure_ascii=False)

    elif mode == 'text2text':
        # Only works for infoseek dataset
        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)
        with open(f"{image_path}/caption_blip.json", 'r', encoding="utf-8") as f:
            all_captions = json.load(f)

        result_storage_path = f"./retrieval_results/{dataset_name}/{mode}"
        embedding_store_path = f"./embedding/{dataset_name}/text/{model_name}"
        os.makedirs(result_storage_path, exist_ok=True)

        if os.path.exists(f"{result_storage_path}/{model_name}.json"):
            with open(f"{result_storage_path}/{model_name}.json", "r", encoding="utf-8") as f:
                now_retrieve_info = json.load(f)
        else:
            now_retrieve_info = []

        for i, item in enumerate(tqdm(all_item)):
            while len(now_retrieve_info) <= i:
                now_retrieve_info.append({})

            now_captions = all_captions[i]
            now_caption = [now_captions[op] for op in all_operations]
            caption_embeddings = embedding_model.get_text_embedding(now_caption)

            with open(f'{embedding_store_path}/{i}.pkl', 'rb') as f:
                txt_embeddings = pickle.load(f)
            results = torch.matmul(caption_embeddings, txt_embeddings.T)  # Matrix of image_count * document_count

            for result, op in zip(results, all_operations):
                all_index = item['gold_index']
                sorted_indices = torch.argsort(result, descending=True).cpu()
                rank_dict = {idx.item(): rank for rank, idx in enumerate(sorted_indices, 1)}  # Ranking starts from 1
                ranks = [rank_dict[idx] for idx in all_index]
                print(op, ranks)
                now_retrieve_info[i][op] = {
                    "ranks": ranks,
                    f"top-{k}": sorted_indices[:k].tolist()
                }

        with open(f"{result_storage_path}/{model_name}.json", 'w', encoding='utf-8') as f:
            json.dump(now_retrieve_info, f, indent=4, ensure_ascii=False)

    elif mode == "encode_image":
        # Only supports viquae
        with open(f"./{dataset_name}_wiki.json", "r", encoding="utf-8") as f:
            wiki_item = json.load(f)
        all_path = [f"./image/{dataset_name}_wiki/" + item['image'] for item in wiki_item]
        all_embeddings = embedding_model.get_image_embedding_batches(all_path)
        os.makedirs(f'./embedding/{dataset_name}/image', exist_ok=True)
        with open(f'./embedding/{dataset_name}/image/{model_name}.pkl', 'wb') as f:
            pickle.dump(all_embeddings, f)

    elif mode == "image2image":
        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)
        # Perform retrieval, image searches text
        # Read retrieval-related files
        result_storage_path = f"./retrieval_results/{dataset_name}/{mode}"
        os.makedirs(result_storage_path, exist_ok=True)

        # Open embedding file
        with open(f'./embedding/{dataset_name}/image/{model_name}.pkl', 'rb') as f:
            embeddings = pickle.load(f)
        all_embeddings_T = embeddings.T.cuda()

        if os.path.exists(f"{result_storage_path}/{model_name}.json"):
            with open(f"{result_storage_path}/{model_name}.json", "r", encoding="utf-8") as f:
                now_retrieve_info = json.load(f)
            print("We have now_retrieve_info")
        else:
            now_retrieve_info = []

        for i, item in enumerate(tqdm(all_item)):
            all_index = item['gold_index']

            while len(now_retrieve_info) <= i:
                now_retrieve_info.append({})

            all_img_path = [f"{image_path}/{i}/{op}.jpg" for op in all_operations]
            img_embeddings = embedding_model.get_image_embedding(all_img_path)

            results = torch.matmul(img_embeddings.cuda(), all_embeddings_T)  # Matrix of image_count * document_count

            for result, op in zip(results, all_operations):
                # Calculate sorted indices (faster on GPU)
                # Sort
                sorted_indices = torch.argsort(result, descending=True).cpu()
                rank_dict = {idx.item(): rank for rank, idx in enumerate(sorted_indices, 1)}  # Ranking starts from 1
                ranks = [rank_dict[idx] for idx in all_index]
                print(op, ranks)
                now_retrieve_info[i][op] = {
                    "ranks": ranks,
                    f"top-{k}": sorted_indices[:k].tolist()
                }

        with open(f"{result_storage_path}/{model_name}.json", 'w', encoding='utf-8') as f:
            json.dump(now_retrieve_info, f, indent=4, ensure_ascii=False)

    elif mode == "encode_fusion":
        # Only supports viquae
        with open(f"./{dataset_name}_wiki.json", "r", encoding="utf-8") as f:
            wiki_item = json.load(f)

        all_path = [f"./image/{dataset_name}_wiki/" + item['image'] for item in wiki_item]
        all_title = [item["title"] for item in wiki_item]

        all_embeddings = embedding_model.get_fusion_embedding_batches(all_title, all_path)
        os.makedirs(f'./embedding/{dataset_name}/fusion', exist_ok=True)
        with open(f'./embedding/{dataset_name}/fusion/{model_name}.pkl', 'wb') as f:
            pickle.dump(all_embeddings, f)

    elif mode == "fusion2fusion":
        # Only for viquae
        with open(f"{dataset_name}.json", 'r', encoding="utf-8") as f:
            all_item = json.load(f)
        # Perform retrieval, image searches text
        # Read retrieval-related files
        result_storage_path = f"./retrieval_results/{dataset_name}/{mode}"
        os.makedirs(result_storage_path, exist_ok=True)
        # Open embedding file
        with open(f"./embedding/{dataset_name}/fusion/{model_name}.pkl", 'rb') as f:
            embeddings = pickle.load(f)
        all_embeddings_T = embeddings.T.cuda()

        if os.path.exists(f"{result_storage_path}/{model_name}.json"):
            with open(f"{result_storage_path}/{model_name}.json", "r", encoding="utf-8") as f:
                now_retrieve_info = json.load(f)
            print("We have now_retrieve_info")
        else:
            now_retrieve_info = []

        for i, item in enumerate(tqdm(all_item)):
            all_index = item['gold_index']

            while len(now_retrieve_info) <= i:
                now_retrieve_info.append({})

            all_img_path = [f"{image_path}/{i}/{op}.jpg" for op in all_operations]

            all_question = [item['question']] * len(all_img_path)
            fusion_embeddings = embedding_model.get_fusion_embedding(all_question, all_img_path)

            results = torch.matmul(fusion_embeddings.cuda(), all_embeddings_T)  # Matrix of image_count * document_count

            for result, op in zip(results, all_operations):
                # Calculate sorted indices (faster on GPU)
                # Sort
                sorted_indices = torch.argsort(result, descending=True).cpu()
                rank_dict = {idx.item(): rank for rank, idx in enumerate(sorted_indices, 1)}  # Ranking starts from 1
                ranks = [rank_dict[idx] for idx in all_index]
                print(op, ranks)
                now_retrieve_info[i][op] = {
                    "ranks": ranks,
                    f"top-{k}": sorted_indices[:k].tolist()
                }

        with open(f"{result_storage_path}/{model_name}.json", 'w', encoding='utf-8') as f:
            json.dump(now_retrieve_info, f, indent=4, ensure_ascii=False)

    else:
        raise ValueError(f"Not Implemented: {mode}")
"""
conda activate embedding
clear
python get_embedding.py --model_name nomic --mode encode_text --dataset_name infoseek
python get_embedding.py --model_name nomic --mode image2text --dataset_name infoseek
python get_embedding.py --model_name nomic --mode encode_image --dataset_name viquae
python get_embedding.py --model_name nomic --mode image2image --dataset_name viquae

conda activate gme
clear
python get_embedding.py --model_name gme --mode encode_fusion --dataset_name viquae
python get_embedding.py --model_name gme --mode fusion2fusion --dataset_name viquae


conda activate lavis
clear
python get_embedding.py --model_name nomic --mode caption_image --dataset_name infoseek
python get_embedding.py --model_name nomic --mode text2text --dataset_name infoseek

"""
