import json
import base64
import os
from io import BytesIO
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import openai
import requests
from tqdm import tqdm
import argparse
import gc


# GroundingDINO imports
try:
    import groundingdino.datasets.transforms as T
    from groundingdino.models import build_model
    from groundingdino.util import box_ops
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap

    GROUNDING_DINO_AVAILABLE = True
except ImportError:
    GROUNDING_DINO_AVAILABLE = False
    print("Warning: GroundingDINO not available. 'locate' tool will not work.")


class ImageProcessor:
    """Image processing toolkit - implemented based on OpenCV"""

    def __init__(self, grounding_dino_config="./configs/GroundingDINO_config.py", grounding_dino_checkpoint="./configs/groundingdino.pth", cpu_only=False):
        """
        Initialize image processor

        Args:
            grounding_dino_config: Path to GroundingDINO config file
            grounding_dino_checkpoint: Path to GroundingDINO model weights
        """
        self.grounding_model = None
        self.cpu_only = cpu_only
        self.device = "cuda" if not cpu_only and torch.cuda.is_available() else "cpu"
        self._active_tensors = []
        if GROUNDING_DINO_AVAILABLE and grounding_dino_config and grounding_dino_checkpoint:
            self.grounding_model = self._load_grounding_model(
                grounding_dino_config,
                grounding_dino_checkpoint
            )
            print(f"GroundingDINO loaded on {self.device}")

    def __del__(self):
        """Ensure GPU resources are released when object is destroyed"""
        self.cleanup_gpu_memory()
        if self.grounding_model is not None:
            del self.grounding_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def cleanup_gpu_memory(self):
        """Explicitly clean up GPU memory"""
        # Delete all tracked tensors
        for tensor in self._active_tensors:
            del tensor
        self._active_tensors.clear()

        # Force cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.cuda.synchronize()  # Ensure all operations are completed

    def _load_grounding_model(self, config_path, checkpoint_path, cpu_only=False):
        """Load GroundingDINO model"""
        args = SLConfig.fromfile(config_path)
        args.device = self.device
        model = build_model(args)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        model = model.to(self.device)
        model.eval()
        return model

    @staticmethod
    def rotate(image: np.ndarray, degrees: int) -> np.ndarray:
        """
        Rotate image
        Args:
            image: OpenCV image (numpy array)
            degrees: Rotation angle (90, 180, or 270)
        Returns:
            Rotated image
        """
        if degrees == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif degrees == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        elif degrees == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            raise ValueError("degrees must be 90, 180, or 270")

    @staticmethod
    def flip(image: np.ndarray, direction: str) -> np.ndarray:
        """
        Flip image
        Args:
            image: OpenCV image
            direction: Flip mode ('horizontal', 'vertical', or 'both')
        Returns:
            Flipped image
        """
        flip_modes = {
            'horizontal': 1,
            'vertical': 0,
            'both': -1
        }

        if direction not in flip_modes:
            raise ValueError("direction must be 'horizontal', 'vertical', or 'both'")

        return cv2.flip(image, flip_modes[direction])

    @staticmethod
    def lum(image: np.ndarray, factor: float) -> np.ndarray:
        """
        Adjust image brightness
        Args:
            image: OpenCV image
            factor: Brightness adjustment factor (>1.0 to brighten, <1.0 to darken)
        Returns:
            Brightness-adjusted image
        """
        image_float = image.astype(np.float32)
        brightened = image_float * factor
        brightened = np.clip(brightened, 0, 255)
        return brightened.astype(np.uint8)

    @staticmethod
    def get_gaussian_kernel(kernel_size, sigma=0):
        """Generate Gaussian kernel"""
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel = kernel @ kernel.T
        return kernel

    @staticmethod
    def convolve2d_torch(input_tensor, kernel_tensor, mode='same'):
        """Convolution implemented with PyTorch"""
        pad_h = kernel_tensor.shape[2] // 2
        pad_w = kernel_tensor.shape[3] // 2
        padded = F.pad(input_tensor, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
        output = F.conv2d(padded, kernel_tensor, groups=input_tensor.shape[1])
        return output

    def richardson_lucy_torch(self, blurred_image, iterations=30, kernel_size=15):
        """Richardson-Lucy deblurring algorithm accelerated with PyTorch"""
        device = self.device
        kernel = self.get_gaussian_kernel(kernel_size, 0)

        # Convert to torch tensor
        if len(blurred_image.shape) == 3:
            img_tensor = torch.from_numpy(blurred_image).double().to(device)
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
        else:
            img_tensor = torch.from_numpy(blurred_image).double().to(device)
            img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)

        # Prepare convolution kernel
        kernel_tensor = torch.from_numpy(kernel).double().to(device)
        kernel_tensor = torch.flip(kernel_tensor, [0, 1])
        kernel_tensor = kernel_tensor.unsqueeze(0).unsqueeze(0)

        if len(blurred_image.shape) == 3:
            kernel_tensor = kernel_tensor.repeat(3, 1, 1, 1)

        kernel_flipped = torch.flip(kernel_tensor, [2, 3])
        estimate = img_tensor.clone()

        # Richardson-Lucy iteration
        for _ in range(iterations):
            conv_estimate = self.convolve2d_torch(estimate, kernel_tensor)
            relative_blur = img_tensor / (conv_estimate + 1e-10)
            correction = self.convolve2d_torch(relative_blur, kernel_flipped)
            estimate = estimate * correction

        # Convert back to numpy
        if len(blurred_image.shape) == 3:
            result = estimate.squeeze(0).permute(1, 2, 0).cpu().numpy()
        else:
            result = estimate.squeeze().cpu().numpy()

        return np.clip(result, 0, 255).astype(np.uint8)

    def deblur(self, image: np.ndarray) -> np.ndarray:
        """Deblur image"""
        return self.richardson_lucy_torch(image)

    @staticmethod
    def denoise(image: np.ndarray, method='auto', h=10, hColor=10) -> np.ndarray:
        """
        Remove image noise
        Args:
            image: OpenCV image
            method: Denoising method ('auto', 'nlm', 'bilateral', 'median', 'wavelet')
            h: Non-local means denoising parameter
            hColor: Color component filtering strength for non-local means denoising on color images
        Returns:
            Denoised image
        """
        # Ensure image is uint8 type
        if image.dtype != np.uint8:
            image = np.uint8(np.clip(image, 0, 255))

        # Automatically select method
        if method == 'auto':
            if len(image.shape) == 3:
                method = 'nlm_color'
            else:
                gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                gradient = cv2.Sobel(gray, cv2.CV_64F, 1, 1)
                noise_level = np.std(gradient)
                method = 'wavelet' if noise_level > 50 else 'nlm'

        # Apply denoising method
        if method == 'nlm' and len(image.shape) == 2:
            denoised = cv2.fastNlMeansDenoising(image, None, h=h)
        elif method in ['nlm_color', 'auto'] and len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(image, None, h=h, hColor=hColor)
        elif method == 'bilateral':
            denoised = cv2.bilateralFilter(image, d=-1, sigmaColor=75, sigmaSpace=75)
        elif method == 'median':
            denoised = cv2.medianBlur(image, 5)
        else:
            # Default to non-local means
            if len(image.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(image, None, h=h, hColor=hColor)
            else:
                denoised = cv2.fastNlMeansDenoising(image, None, h=h)

        return denoised

    @staticmethod
    def crop(image: np.ndarray, bbox: Dict[str, List[int]]) -> np.ndarray:
        """
        Crop image (keep specified region)
        Args:
            image: OpenCV image
            bbox: Bounding box dictionary {"top_left": [x, y], "bottom_right": [x, y]}
        Returns:
            Cropped image
        """
        x1, y1 = bbox["top_left"]
        x2, y2 = bbox["bottom_right"]
        return image[y1:y2, x1:x2]

    @staticmethod
    def fill(image: np.ndarray, bbox: Dict[str, List[int]]) -> np.ndarray:
        """
        Fill image (remove specified region, fill with white)
        Args:
            image: OpenCV image
            bbox: Bounding box dictionary {"top_left": [x, y], "bottom_right": [x, y]}
        Returns:
            Filled image
        """
        x1, y1 = bbox["top_left"]
        x2, y2 = bbox["bottom_right"]
        img_copy = image.copy()
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (255, 255, 255), -1)
        return img_copy

    def locate(self, image: np.ndarray, prompt: str, box_threshold=0.3, text_threshold=0.25) -> Dict[str, Any]:
        """
        Locate target using GroundingDINO
        Args:
            image: OpenCV image
            prompt: Target description text
            box_threshold: Bounding box threshold
            text_threshold: Text threshold
        Returns:
            Dictionary containing coordinates: {"top_left": [x, y], "bottom_right": [x, y]}
        """
        if not GROUNDING_DINO_AVAILABLE or self.grounding_model is None:
            raise RuntimeError("GroundingDINO not available or model not loaded")
        device = next(self.grounding_model.parameters()).device
        # Convert OpenCV BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        from PIL import Image
        image_pil = Image.fromarray(image_rgb)

        # Image preprocessing
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        image_tensor, _ = transform(image_pil, None)
        image_tensor = image_tensor.to(device)
        # Text preprocessing
        caption = prompt.lower().strip()
        if not caption.endswith("."):
            caption = caption + "."

        # Inference
        device = next(self.grounding_model.parameters()).device
        image_tensor = image_tensor.to(device)

        with torch.no_grad():
            outputs = self.grounding_model(image_tensor[None].to(device), captions=[caption])

        logits = outputs["pred_logits"].sigmoid()[0].cpu()
        boxes = outputs["pred_boxes"][0].cpu()
        del outputs

        # Filter results
        logits_filt = logits.cpu().clone()
        boxes_filt = boxes.cpu().clone()
        filt_mask = logits_filt.max(dim=1)[0] > box_threshold
        logits_filt = logits_filt[filt_mask]
        boxes_filt = boxes_filt[filt_mask]

        if len(boxes_filt) == 0:
            raise ValueError(f"No objects detected for prompt: {prompt}")

        # Convert coordinates: from normalized (cx, cy, w, h) to pixel coordinates (x0, y0, x1, y1)
        H, W = image.shape[:2]
        boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes_filt)
        boxes_xyxy = boxes_xyxy * torch.Tensor([W, H, W, H])
        boxes_xyxy = boxes_xyxy.int()

        # Return the first detected bounding box
        x0, y0, x1, y1 = boxes_xyxy[0].tolist()
        self.cleanup_gpu_memory()
        return {
            "top_left": [int(x0), int(y0)],
            "bottom_right": [int(x1), int(y1)]
        }


class VisualRAGPipeline:
    """Main Pipeline for Visual RAG system"""

    def __init__(self,
                 port_vlm: int = 30000,
                 vlm_model: str = "Qwen/Qwen3-VL-4B-Instruct",
                 retrieval_port: int = 5000):
        """
        Initialize RAG Pipeline

        Args:
            port_vlm: Port for VLM service
            vlm_model: Model name
            retrieval_port: Port for retrieval service, takes query and returns context list
        """
        if vlm_model.find('gpt') != -1:
            self.client = openai.OpenAI(api_key="YOUR_API_KEY")   # OpenAI API, please change to your key
        else:
            # Model deployed with sglang
            self.client = openai.OpenAI(base_url=f"http://127.0.0.1:{port_vlm}/v1", api_key="None", timeout=2000.0)
        self.model = vlm_model
        self.processor = ImageProcessor()
        self.retrieval_service_url = f"http://localhost:{retrieval_port}"

    def numpy_to_base64(self, image: np.ndarray) -> str:
        """Convert OpenCV image to base64 string"""
        # Convert OpenCV BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Encode as JPEG
        success, buffer = cv2.imencode('.jpg', image_rgb)
        if not success:
            raise ValueError("Failed to encode image")
        return base64.b64encode(buffer).decode()

    def call_vlm(self, image: np.ndarray, prompt: str, temperature: float = 0.0) -> str:
        """Call VLM model"""
        img_base64 = self.numpy_to_base64(image)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
                    }
                ]
            }],
            temperature=temperature,
            max_tokens=1024
        )

        return response.choices[0].message.content

    def call_retrieval_service(self, image_path: str, top_k: int = 5) -> List[str]:
        """
        Call remote retrieval service
        Args:
            image_path: Query image path
            top_k: Return top-k results
        Returns:
            List of retrieved captions
        """
        if not self.retrieval_service_url:
            raise ValueError("Retrieval service URL not configured")

        try:
            response = requests.post(
                f"{self.retrieval_service_url}/retrieve",
                json={'image_path': image_path, 'top_k': top_k},
                timeout=30
            )
            response.raise_for_status()

            data = response.json()
            if data.get('success'):
                return data.get('results', [])
            else:
                print(f"Retrieval service error: {data.get('error')}")
                return []

        except requests.exceptions.RequestException as e:
            print(f"Failed to call retrieval service: {e}")
            return []

    def decide_image_processing(self, image: np.ndarray, question: str) -> List[Dict[str, Any]]:
        """
        Step 1: Determine if image preprocessing is needed
        Returns list of operations to perform
        """
        prompt = f"""Given this image and the question: "{question}"

Please analyze if the image needs any preprocessing before retrieval or answering the question. Consider:
- Is the image rotated incorrectly?
- Is it flipped?
- Is it too dark or too bright?
- Is it blurry or noisy?
- Does it need cropping or masking to focus on relevant parts or remove distractions?

Available tools:

1. rotate
   - Parameters: {{"degrees": int}}  # Must be 90, 180, or 270
   - Purpose: Rotate the image clockwise
   
2. flip
   - Parameters: {{"direction": str}}  # "horizontal", "vertical", or "both"
   - Purpose: Flip/mirror the image
   
3. lum
   - Parameters: {{"factor": float}}  # >1.0 to brighten, <1.0 to darken
   - Purpose: Adjust image brightness
   
4. deblur
   - Parameters: none
   - Purpose: Remove blur and sharpen the image
   
5. denoise
   - Parameters: none
   - Purpose: Remove noise from the image
   
6. locate
   - Parameters: {{"prompt": str}}  # Description of object to find
   - Purpose: Find object coordinates in the image
   - Returns: {{"top_left": [x, y], "bottom_right": [x, y]}}
   - Note: Use this FIRST when you need coordinates for crop/fill
   
7. crop
   - Parameters: {{"bbox": dict}}  # Format: {{"top_left": [x, y], "bottom_right": [x, y]}}
   - Purpose: Keep ONLY the specified region, discard everything else
   - Use case: Focus on a specific object or area
   - Note: Usually used after locate to get the bbox
   
8. fill
   - Parameters: {{"bbox": dict}}  # Format: {{"top_left": [x, y], "bottom_right": [x, y]}}
   - Purpose: MASK OUT/HIDE the specified region by filling it with white
   - Use case: Remove watermarks, logos, distracting text, or irrelevant objects
   - Note: Usually used after locate to get the bbox


Respond in JSON format with a list of operations to perform in order:
{{
  "operations": [
    {{"tool": "rotate", "params": {{"degrees": 90}}}},
    {{"tool": "lum", "params": {{"factor": 1.5}}}}
  ]
}}

If no preprocessing is needed, return: {{"operations": []}}

Only respond with valid JSON, no other text."""

        result = self.call_vlm(image, prompt)

        # Parse JSON response
        try:
            result = result.strip()
            if "```json" in result:
                result = result.split("```json")[1].split("```")[0]
            elif "```" in result:
                result = result.split("```")[1].split("```")[0]

            operations_dict = json.loads(result)
            return operations_dict.get("operations", [])
        except Exception as e:
            print(f"Failed to parse operations: {e}, raw response: {result}")
            return []

    def execute_image_operations(self, image: np.ndarray, operations: List[Dict[str, Any]]) -> np.ndarray:
        """Execute image processing operations"""
        current_image = image.copy()
        locate_result = None  # Store locate result for subsequent use
        for op in operations:
            try:
                tool = op.get("tool")
                params = op.get("params", {})
                print(f"Executing {tool} with params {params}")

                if tool == "rotate":
                    current_image = self.processor.rotate(current_image, params["degrees"])

                elif tool == "flip":
                    current_image = self.processor.flip(current_image, params["direction"])

                elif tool == "lum":
                    current_image = self.processor.lum(current_image, params["factor"])

                elif tool == "deblur":
                    current_image = self.processor.deblur(current_image)

                elif tool == "denoise":
                    current_image = self.processor.denoise(current_image)

                elif tool == "locate":
                    # locate returns coordinate dictionary, save for subsequent crop/fill use
                    locate_result = self.processor.locate(current_image, params["prompt"])
                    print(f"Located coordinates: {locate_result}")

                elif tool == "crop":
                    # Get bbox: may be directly provided or reference locate result
                    bbox = params.get("bbox")
                    if bbox == "USE_LOCATE_RESULT" or bbox is None:
                        if locate_result is None:
                            print("Error: crop requires bbox but no locate result available")
                            continue
                        bbox = locate_result
                    current_image = self.processor.crop(current_image, bbox)

                elif tool == "fill":
                    # Get bbox: may be directly provided or reference locate result
                    bbox = params.get("bbox")
                    if bbox == "USE_LOCATE_RESULT" or bbox is None:
                        if locate_result is None:
                            print("Error: fill requires bbox but no locate result available")
                            continue
                        bbox = locate_result
                    current_image = self.processor.fill(current_image, bbox)

                else:
                    print(f"Unknown tool: {tool}")

            except Exception as e:
                print(f"Error executing {op}: {e}")
                import traceback
                traceback.print_exc()

        return current_image

    def decide_retrieval(self, image: np.ndarray, question: str) -> bool:
        """Step 2: Determine if retrieval is needed"""
        prompt = f"""Given this image and the question: "{question}"

Can you answer this question directly from the image, or do you need additional external knowledge/context?

Respond in JSON format:
{{
  "need_retrieval": true/false,
  "reason": "brief explanation"
}}

Only respond with valid JSON, no other text."""
        result = self.call_vlm(image, prompt)
        try:
            result = result.strip()
            if "```json" in result:
                result = result.split("```json")[1].split("```")[0]
            elif "```" in result:
                result = result.split("```")[1].split("```")[0]

            decision = json.loads(result)
            print(f"Retrieval decision: {decision['need_retrieval']}, reason: {decision['reason']}")
            return decision.get("need_retrieval", False)
        except Exception as e:
            print(f"Failed to parse retrieval decision: {e}, defaulting to False")
            return False

    def answer_with_context(self, image: np.ndarray, question: str, context: Optional[List[str]] = None) -> str:
        """Step 3: Answer question based on image and optional context"""
        if context:
            context_text = "\n\n".join([f"[Context {i + 1}]: {ctx}" for i, ctx in enumerate(context)])
            prompt = f"""Reference Context:
{context_text}

Question: {question}

Please answer the question based on the image and the provided context. Please direct answer the question."""
        else:
            prompt = f"Question: {question}\n\nPlease answer based on the image. Please direct answer the question."

        answer = self.call_vlm(image, prompt)
        return answer

    def run(self, image_path: str, question: str, result_path: str, idx: int, op: str) -> Dict[str, Any]:
        """
        Run complete RAG Pipeline

        Args:
            image_path: Image path
            question: Question text
            result_path: Path to store intermediate variables and results

        Returns:
            Dictionary containing processing results
        """
        image = cv2.imread(image_path)
        os.makedirs(result_path, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Question: {question}")
        print(f"{'=' * 60}\n")

        # Step 1: Determine and execute image preprocessing
        print("Step 1: Analyzing if image preprocessing is needed...")
        operations = self.decide_image_processing(image, question)

        if operations:
            print(f"Found {len(operations)} operations to perform")
            processed_image = self.execute_image_operations(image, operations)
            if processed_image.size == 0:
                processed_image = image.copy()
            flag_process = True
            cv2.imwrite(f"{result_path}/processed_{op}.jpg", processed_image)
        else:
            print("No preprocessing needed")
            processed_image = image
            flag_process = False

        # Step 2: Determine if retrieval is needed
        print("\nStep 2: Deciding if retrieval is needed...")
        need_retrieval = self.decide_retrieval(processed_image, question)

        # Need to save img because we use img for retrieval

        context = None
        if need_retrieval:
            if self.retrieval_service_url:
                print("Performing retrieval using remote service...")
                if flag_process:
                    # By default, processed image is stored at {result_path}/processed_{op}.jpg
                    context = self.call_retrieval_service(f"{result_path}/processed_{op}.jpg")
                else:
                    context = self.call_retrieval_service(image_path)
                print(f"Retrieved {len(context)} context passages")
            else:
                print("Retrieval needed but no retrieval method configured")

        # Step 3: Generate final answer
        print("\nStep 3: Generating final answer...")
        answer = self.answer_with_context(processed_image, question, context)

        # Step 4: Force retrieval if not already retrieved
        if not need_retrieval:
            if flag_process:
                context = self.call_retrieval_service(f"{result_path}/processed_{op}.jpg")
            else:
                context = self.call_retrieval_service(image_path)
            force_rag_ans = self.answer_with_context(processed_image, question, context)
        else:
            # Already retrieved, result is consistent with retrieval after thinking
            force_rag_ans = answer
        print(f"\n{'=' * 60}")
        print(f"Final Answer: {answer}")
        print(f"{'=' * 60}\n")
        now_result = {
            "question": question,
            "operations_performed": operations,
            "retrieval_used": need_retrieval,
            "context": context,
            "answer": answer,
            "force_rag_ans": force_rag_ans
        }
        # All results are stored in f"{result_path}/processed_{op}.json"
        with open(f"{result_path}/processed_{op}.json", 'w', encoding='utf-8') as f:
            json.dump(now_result, f, indent=4, ensure_ascii=False)

        return now_result

    def direct_run_vlm(self, image_path: str, question: str, result_path: str, mode: str, context: List[str] = None):
        """Directly run VLM without determining retrieval or image processing"""
        image = cv2.imread(image_path)
        os.makedirs(result_path, exist_ok=True)

        answer = self.answer_with_context(image, question, context)

        now_result = {
            "question": question,
            "mode": mode,
            "context": context,
            "answer": answer
        }

        with open(f"{result_path}/{mode}.json", 'w', encoding='utf-8') as f:
            json.dump(now_result, f, indent=4, ensure_ascii=False)

        return now_result

    def run_without_process(self, image_path: str, question: str, result_path: str, idx: int, op: str) -> Dict[str, Any]:
        """
        Run RAG Pipeline without model thinking about processing. Processing is divided into gold and no-process, so directly read image

        Args:
            image_path: Image path
            question: Question text
            result_path: Path to store intermediate variables and results
            op: If no processing, directly input op; if gold processing, input reverse_op
        Returns:
            Dictionary containing processing results
        """
        image = cv2.imread(image_path)
        os.makedirs(result_path, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Question: {question}")
        print(f"{'=' * 60}\n")

        # Step 1: Determine and execute image preprocessing
        # This step is not needed

        # Step 2: Determine if retrieval is needed
        print("\nStep 2: Deciding if retrieval is needed...")
        need_retrieval = self.decide_retrieval(image, question)

        context = None
        if need_retrieval:
            if self.retrieval_service_url:
                print("Performing retrieval using remote service...")
                context = self.call_retrieval_service(image_path)
                print(f"Retrieved {len(context)} context passages")
            else:
                print("Retrieval needed but no retrieval method configured")

        # Step 3: Generate final answer
        print("\nStep 3: Generating final answer...")
        answer = self.answer_with_context(image, question, context)

        # Step 4: Force retrieval if not already retrieved
        if not need_retrieval:
            context = self.call_retrieval_service(image_path)
            force_rag_ans = self.answer_with_context(image, question, context)
        else:
            # Already retrieved, result is consistent with retrieval after thinking
            force_rag_ans = answer
        print(f"\n{'=' * 60}")
        print(f"Final Answer: {answer}")
        print(f"{'=' * 60}\n")
        now_result = {
            "question": question,
            "operations_performed": None,
            "retrieval_used": need_retrieval,
            "context": context,
            "answer": answer,
            "force_rag_ans": force_rag_ans
        }

        with open(f"{result_path}/{op}.json", 'w', encoding='utf-8') as f:
            json.dump(now_result, f, indent=4, ensure_ascii=False)

        return now_result

    def run_step_1(self, image_path: str, question: str, result_path: str, idx: int, op: str) -> Dict[str, Any]:
        """
        Only run step 1, determine if preprocessing is needed

        Args:
            image_path: Image path
            question: Question text
            result_path: Path to store intermediate variables and results

        Returns:
            Dictionary containing processing results
        """
        image = cv2.imread(image_path)
        os.makedirs(result_path, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Question: {question}")
        print(f"{'=' * 60}\n")

        # Step 1: Determine and execute image preprocessing
        print("Step 1: Analyzing if image preprocessing is needed...")
        operations = self.decide_image_processing(image, question)

        if operations:
            print(f"Found {len(operations)} operations to perform")
            processed_image = self.execute_image_operations(image, operations)
            if processed_image.size == 0:
                processed_image = image.copy()
            flag_process = True
            cv2.imwrite(f"{result_path}/processed_{op}.jpg", processed_image)
        else:
            print("No preprocessing needed")
            processed_image = image
            flag_process = False

        now_result = {
            "question": question,
            "operations_performed": operations,
        }

        with open(f"{result_path}/processed_{op}.json", 'w', encoding='utf-8') as f:
            json.dump(now_result, f, indent=4, ensure_ascii=False)

        return now_result

    def run_step_2_3(self, image_path: str, question: str, result_path: str, idx: int, op: str) -> Dict[str, Any]:
        """
        Run steps 2 and 3 of RAG Pipeline: determine retrieval and generate final answer

        Args:
            image_path: Image path
            question: Question text
            result_path: Path to store intermediate variables and results

        Returns:
            Dictionary containing processing results
        """
        with open(f"{result_path}/processed_{op}.json", "r", encoding="utf-8") as f:
            now_result = json.load(f)

        if os.path.exists(f"{result_path}/processed_{op}.jpg"):
            processed_image = cv2.imread(f"{result_path}/processed_{op}.jpg")
            flag_process = True
        else:
            processed_image = cv2.imread(image_path)
            flag_process = False

        # Step 2: Determine if retrieval is needed
        print("\nStep 2: Deciding if retrieval is needed...")
        need_retrieval = self.decide_retrieval(processed_image, question)

        # Need to save img because we use img for retrieval

        context = None
        if need_retrieval:
            if self.retrieval_service_url:
                print("Performing retrieval using remote service...")
                if flag_process:
                    context = self.call_retrieval_service(f"{result_path}/processed_{op}.jpg")
                else:
                    context = self.call_retrieval_service(image_path)
                print(f"Retrieved {len(context)} context passages")
            else:
                print("Retrieval needed but no retrieval method configured")

        # Step 3: Generate final answer
        print("\nStep 3: Generating final answer...")
        answer = self.answer_with_context(processed_image, question, context)

        # Step 4: Force retrieval if not already retrieved
        if not need_retrieval:
            if flag_process:
                context = self.call_retrieval_service(f"{result_path}/processed_{op}.jpg")
            else:
                context = self.call_retrieval_service(image_path)
            force_rag_ans = self.answer_with_context(processed_image, question, context)
        else:
            # Already retrieved, result is consistent with retrieval after thinking
            force_rag_ans = answer
        print(f"\n{'=' * 60}")
        print(f"Final Answer: {answer}")
        print(f"{'=' * 60}\n")
        now_result["retrieval_used"] = need_retrieval
        now_result["context"] = context
        now_result["answer"] = answer
        now_result["force_rag_ans"] = force_rag_ans

        with open(f"{result_path}/processed_{op}.json", 'w', encoding='utf-8') as f:
            json.dump(now_result, f, indent=4, ensure_ascii=False)

        return now_result


# Usage example
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # Add command line arguments to this parser
    parser.add_argument('--model_name', type=str, required=True)      # Model name, e.g., Qwen/Qwen3-VL-4B-Instruct
    parser.add_argument('--result_path', type=str, required=True)     # Storage location, e.g., pipeline_result/qwen_4B
    parser.add_argument('--dataset_name', type=str, default='infoseek')  # Dataset name, default is infoseek
    parser.add_argument('--port', type=int)            # VLM interface port, not needed for closed-source models
    parser.add_argument('--retrieval_port', type=int, default=5000)   # Retrieval interface port, not needed if retrieval is not required
    parser.add_argument('--start_idx', type=int, default=0)   # Starting index for testing, convenient for parallelization
    parser.add_argument('--end_idx', type=int, default=1128)   # Ending index for testing, convenient for parallelization
    parser.add_argument('--force_run', type=bool, default=False)   # True to force run, if False, skip if JSON file exists
    parser.add_argument('--mode', type=str, default="")        # Select mode
    # All possible values for mode: llm: let LLM directly answer questions; gold: use gold context, let LLM answer questions; pipeline: normal pipeline run, including step1 image processing, step2 retrieval, step3 answer questions
    # no_process: do not execute step1, execute all other steps; only_step_1: only execute step_1; step_2_3: execute step2 and step3, this split allows using SFT model for first step and original model for last two steps
    # Specify all operations to test here
    all_operations = ['ori', "rot", "flip", "lum", "blur", "gauss", "crop", "expand", "over", "water", "real"]

    args = parser.parse_args()
    result_path = args.result_path
    model_name = args.model_name
    port = args.port
    force_run = args.force_run
    dataset_name = args.dataset_name
    mode = args.mode

    print(model_name)
    # Initialize Pipeline
    pipeline = VisualRAGPipeline(port_vlm=port, retrieval_port=args.retrieval_port, vlm_model=model_name)
    with open(f"{dataset_name}.json", "r", encoding="utf-8") as file:
        all_data = json.load(file)
    with open(f"process_information_{dataset_name}.json", "r", encoding="utf-8") as f:
        all_info = json.load(f)

    for idx in tqdm(range(args.start_idx, args.end_idx), desc='Generating'):  # len(all_data)
        data = all_data[idx]
        # Run LLM
        if mode == 'llm':
            flag_llm = os.path.exists(f"./{result_path}/{idx}/llm.json")
            if flag_llm:
                with open(f"./{result_path}/{idx}/llm.json", "r", encoding="utf-8") as f:
                    now_result = json.load(f)
                if "answer" in now_result and type(now_result["answer"]) is str and len(now_result["answer"]) != 0:
                    flag_llm = True
                else:
                    flag_llm = False

            if force_run or not flag_llm:
                llm_result = pipeline.direct_run_vlm(
                    image_path=f"./image/{dataset_name}/{idx}/ori.jpg",
                    question=data["question"],
                    result_path=f"./{result_path}/{idx}",
                    mode='llm',
                    context=None
                )
        # Run gold
        elif mode == 'gold':
            # Run gold
            gold_context = [f"title: {d['title']}\ntext: {d['text']}" for d in data["gold_context"]]
            # Check if gold is correct
            flag_gold = os.path.exists(f"./{result_path}/{idx}/gold.json")
            if flag_gold:
                with open(f"./{result_path}/{idx}/gold.json", "r", encoding="utf-8") as f:
                    now_result = json.load(f)
                if "answer" in now_result and type(now_result["answer"]) is str and len(now_result["answer"]) != 0:
                    flag_gold = True
                else:
                    flag_gold = False

            if force_run or not flag_gold:
                gold_result = pipeline.direct_run_vlm(
                    image_path=f"./image/{dataset_name}/{idx}/ori.jpg",
                    question=data["question"],
                    result_path=f"./{result_path}/{idx}",
                    mode='gold',
                    context=gold_context
                )
        # Run all pipeline
        elif mode == 'pipeline':
            # Run Pipeline
            for operation in tqdm(all_operations):
                ques = data["question"]
                if operation == "real":
                    ques = f"According to {all_info[idx]['real']['text_prompt'].lower()}, {ques}"
                if operation == "expand":
                    ques = f"According to {all_info[idx]['expand']['position']} part of the image, {ques}"
                # Check if op already exists, stored as processed_{op}.json
                flag_op = os.path.exists(f"./{result_path}/{idx}/processed_{operation}.json")
                if flag_op:
                    with open(f"./{result_path}/{idx}/processed_{operation}.json", "r", encoding="utf-8") as f:
                        now_result = json.load(f)
                    if "answer" in now_result and type(now_result["answer"]) is str and len(now_result["answer"]) != 0\
                            and "force_rag_ans" in now_result and type(now_result["force_rag_ans"]) is str and len(now_result["force_rag_ans"]) != 0:
                        flag_op = True
                    else:
                        flag_op = False

                if force_run or not flag_op:
                    try:
                        result = pipeline.run(
                            image_path=f"./image/{dataset_name}/{idx}/{operation}.jpg",
                            question=ques,
                            result_path=f"./{result_path}/{idx}",
                            idx=idx,
                            op=operation
                        )
                    except Exception as e:
                        print(f"Error: {e}")
        elif mode == 'no_process':
            # Pipeline without pre-processing. Only execute Step_2 and Step_3, mainly for testing reverse performance and no-processing performance
            all_reverse_operations = ["reverse_" + op for op in all_operations if op != 'ori']
            # If you don't want to run reverse_{op}, set all_reverse_operations to []
            for operation in tqdm(all_operations + all_reverse_operations):
                # Run Pipeline
                ques = data["question"]
                if operation == "real":
                    ques = f"According to {all_info[idx]['real']['text_prompt'].lower()}, {ques}"
                if operation == "expand":
                    ques = f"According to {all_info[idx]['expand']['position']} part of the image, {ques}"

                flag_op = os.path.exists(f"./{result_path}/{idx}/{operation}.json")
                if flag_op:
                    with open(f"./{result_path}/{idx}/{operation}.json", "r", encoding="utf-8") as f:
                        now_result = json.load(f)
                    if "answer" in now_result and type(now_result["answer"]) is str and len(now_result["answer"]) != 0\
                            and "force_rag_ans" in now_result and type(now_result["force_rag_ans"]) is str and len(now_result["force_rag_ans"]) != 0:
                        flag_op = True
                    else:
                        flag_op = False

                if force_run or not flag_op:
                    result = pipeline.run_without_process(
                        image_path=f"./image/{dataset_name}/{idx}/{operation}.jpg",
                        question=ques,
                        result_path=f"./{result_path}/{idx}",
                        idx=idx,
                        op=operation
                    )
        elif mode == 'only_step_1':
            for operation in tqdm(all_operations):
                ques = data["question"]
                if operation == "real":
                    ques = f"According to {all_info[idx]['real']['text_prompt'].lower()}, {ques}"
                if operation == "expand":
                    ques = f"According to {all_info[idx]['expand']['position']} part of the image, {ques}"

                if (not os.path.exists(f"./{result_path}/{idx}/processed_{operation}.json") or
                        "operations_performed" not in now_result):
                    result = pipeline.run_step_1(
                        image_path=f"./image/{dataset_name}/{idx}/{operation}.jpg",
                        question=ques,
                        result_path=f"./{result_path}/{idx}",
                        idx=idx,
                        op=operation
                    )
        elif args.mode == 'step_2_3':
            for operation in tqdm(all_operations):
                ques = data["question"]
                if operation == "real":
                    ques = f"According to {all_info[idx]['real']['text_prompt'].lower()}, {ques}"
                if operation == "expand":
                    ques = f"According to {all_info[idx]['expand']['position']} part of the image, {ques}"
                flag_op = os.path.exists(f"./{result_path}/{idx}/processed_{operation}.json")

                if flag_op:
                    with open(f"./{result_path}/{idx}/processed_{operation}.json", "r", encoding="utf-8") as f:
                        now_result = json.load(f)
                    if "answer" in now_result and type(now_result["answer"]) is str and len(
                            now_result["answer"]) != 0 \
                            and "force_rag_ans" in now_result and type(
                        now_result["force_rag_ans"]) is str and len(now_result["force_rag_ans"]) != 0:
                        flag_op = True
                    else:
                        flag_op = False

                if force_run or not flag_op:
                    result = pipeline.run_step_2_3(
                        image_path=f"./image/{dataset_name}/{idx}/{operation}.jpg",
                        question=ques,
                        result_path=f"./{result_path}/{idx}",
                        idx=idx,
                        op=operation
                    )

"""
1. First, Run Sglang Service:

conda activate sglang
clear

CUDA_VISIBLE_DEVICES=0,1 \
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-VL-4B-Instruct \
  --tp-size 2 \
  --cuda-graph-max-bs 16 \
  --port 30000 \
  --mem-fraction-static 0.4 \
  --max-running-requests 8

2. Then run the rretrieval service:

conda activate qwen
clear

python retrieval_service.py \
    --port 5000 \
    --dataset infoseek.json \
    --embedding_dir ./embedding/infoseek/text/nomic/ \
    --device cuda \
    --batch_size 32

3. Finally, run this pipeline
conda activate GroundingDINO
clear

CUDA_VISIBLE_DEVICES=2 python pipeline.py \
    --model_name "Qwen/Qwen3-VL-4B-Instruct" \
    --result_path "pipeline_result/qwen_4B" \
    --port 30000 \
    --retrieval_port 5000 \
    --mode pipeline
"""
