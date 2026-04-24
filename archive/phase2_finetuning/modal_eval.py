import modal
import os
import json
import time
from pathlib import Path

# Simplified image without full leap-finetune install to avoid build errors
image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).pip_install(
    "torch",
    "torchvision",
    "transformers>=4.45.0",
    "pillow",
    "accelerate",
    "tqdm",
    "pyyaml"
)

app = modal.App("vlm-official-eval")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", timeout=3600)
def run_eval(model_id, model_name, num_samples=50):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    from tqdm import tqdm
    import yaml
    import re
    import ast

    # --- Manually implement Liquid IoU logic to avoid library dependencies ---
    def compute_iou(box_a, box_b):
        def norm(b):
            # LFM sometimes outputs 0-1000
            if max(b) > 2.0: return [x/1000.0 for x in b]
            return b
        
        b1, b2 = norm(box_a), norm(box_b)
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area_b = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def parse_bboxes(text):
        """Extract all bboxes from text more robustly."""
        # Clean up text - sometimes model repeats prompt
        if "JSON:" in text:
            text = text.split("JSON:")[-1]

        # Try to find JSON array
        json_match = re.search(r"(\[.*\])", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                boxes = []
                for item in data:
                    if isinstance(item, dict) and "bbox" in item: boxes.append(item["bbox"])
                    elif isinstance(item, list) and len(item) == 4: boxes.append(item)
                if boxes: return boxes
            except: pass

        # Fallback: look for ANY sequence of 4 numbers in brackets or parens
        pattern = r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]"
        matches = re.findall(pattern, text)
        if matches:
            return [[float(x) for x in m] for m in matches]

        return []

    def score_grounding_iou(prediction, ground_truth):
        pred_bboxes = parse_bboxes(prediction)
        gt_data = json.loads(ground_truth)
        gt_bbox = gt_data[0]["bbox"] # Scoring against individual GT box
        
        best_iou = 0
        for pb in pred_bboxes:
            best_iou = max(best_iou, compute_iou(pb, gt_bbox))
            
        return 1.0 if best_iou >= 0.5 else 0.0
    # -----------------------------------------------------------------------

    dataset_base = Path("/data/Electronic Detection.yolo26")
    with open(dataset_base / "data.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_names = config["names"]
    
    image_paths = sorted(list((dataset_base / "train" / "images").glob("*.jpg")))
    test_subset = image_paths[-num_samples:]
    
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    total_iou_hits = 0
    total_objects = 0
    
    print(f"Benchmarking {len(test_subset)} images...")
    for img_path in tqdm(test_subset):
        label_path = dataset_base / "train" / "labels" / (img_path.stem + ".txt")
        gt_bboxes = []
        with open(label_path, "r") as f:
            for line in f:
                cls, x, y, w, h = map(float, line.split())
                gt_bboxes.append({"label": class_names[int(cls)], "bbox": [x-w/2, y-h/2, x+w/2, y+h/2]})
        
        img = Image.open(img_path).convert("RGB")
        prompt = "<image>\nDetect all electronic components in this image and provide their bounding boxes in [x1, y1, x2, y2] format."
        
        inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        parsed_boxes = parse_bboxes(prediction)
        
        if i < 3:
            print(f"\nDEBUG [{model_name}] | Image: {img_path.name}")
            print(f"DEBUG [{model_name}] | Raw: {prediction[:150]}...")
            print(f"DEBUG [{model_name}] | Parsed Boxes: {parsed_boxes}")
            print(f"DEBUG [{model_name}] | GT Box 0: {gt_bboxes[0]['bbox']}")

        for gt in gt_bboxes:
            total_objects += 1
            # Check if this specific GT object is hit by any predicted box
            score = score_grounding_iou(prediction, json.dumps([gt]))
            if score >= 1.0:
                total_iou_hits += 1
                
    return (total_iou_hits / total_objects * 100) if total_objects > 0 else 0

@app.local_entrypoint()
def main():
    print("Starting Base Model Eval...")
    base_acc = run_eval.remote("LiquidAI/LFM2.5-VL-450M", "Base LFM 450M", num_samples=25)
    
    print("Starting Fine-tuned Model Eval...")
    ft_acc = run_eval.remote("erikku-sama/lfm2-electronics-vlm", "Fine-tuned VLM", num_samples=25)
    
    print("\n" + "="*50)
    print("OFFICIAL LIQUID EVALUATION RESULTS")
    print("="*50)
    print(f"{'Model':<25} | {'Grounding Recall (IoU>0.5)'}")
    print("-" * 55)
    print(f"{'Base LFM 450M':<25} | {base_acc:>15.1f}%")
    print(f"{'Fine-tuned VLM':<25} | {ft_acc:>15.1f}%")
    print("="*50)
