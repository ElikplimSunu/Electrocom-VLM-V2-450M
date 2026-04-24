import modal
import os
import json
import time
from pathlib import Path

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

app = modal.App("vlm-final-official-benchmark")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", timeout=3600)
def run_benchmark(model_id, model_name, num_samples=30):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    from tqdm import tqdm
    import yaml
    import re

    def compute_iou(box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def parse_bboxes(text):
        json_match = re.search(r"(\[.*\])", text, re.DOTALL)
        if not json_match: return []
        try:
            data = json.loads(json_match.group(1))
            boxes = []
            for item in data:
                if isinstance(item, dict) and "bbox" in item:
                    boxes.append({"label": str(item.get("label", "unknown")), "bbox": item["bbox"]})
            return boxes
        except: return []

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
    
    total_objects = 0
    hits_iou_05 = 0
    total_tokens = 0
    total_time = 0
    
    for img_path in tqdm(test_subset):
        label_path = dataset_base / "train" / "labels" / (img_path.stem + ".txt")
        gt_objects = []
        if not label_path.exists(): continue
        with open(label_path, "r") as f:
            for line in f:
                parts = line.split()
                if not parts: continue
                cls_idx = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                gt_objects.append({"label": class_names[cls_idx], "bbox": [x-w/2, y-h/2, x+w/2, y+h/2]})
                total_objects += 1
        
        img = Image.open(img_path).convert("RGB")
        prompt = "Inspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=input_text, images=img, return_tensors="pt").to("cuda")
        
        start = time.time()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
        duration = time.time() - start
        
        # Decode only new tokens
        new_tokens = generated_ids[0][len(inputs.input_ids[0]):]
        prediction = processor.batch_decode([new_tokens], skip_special_tokens=True)[0]
        pred_objects = parse_bboxes(prediction)
        
        total_tokens += len(new_tokens)
        total_time += duration
        
        for gt in gt_objects:
            best_iou = 0
            for pred in pred_objects:
                if pred["label"].lower() == gt["label"].lower() or pred["label"] == "unknown":
                    best_iou = max(best_iou, compute_iou(pred["bbox"], gt["bbox"]))
            if best_iou >= 0.5:
                hits_iou_05 += 1

    return {
        "model": model_name,
        "accuracy": (hits_iou_05 / total_objects * 100) if total_objects > 0 else 0,
        "tps": total_tokens / total_time if total_time > 0 else 0
    }

@app.local_entrypoint()
def main():
    base_res = run_benchmark.remote("LiquidAI/LFM2.5-VL-450M", "Base LFM 450M")
    ft_res = run_benchmark.remote("erikku-sama/lfm2-electronics-vlm", "Electrocom VLM (Fine-tuned)")
    
    print("\n" + "="*60)
    print("FINAL OFFICIAL BENCHMARK: ELECTRONICS GROUNDING")
    print("="*60)
    print(f"{'Model':<30} | {'Recall (IoU>0.5)':<15} | {'Speed'}")
    print("-" * 60)
    print(f"{base_res['model']:<30} | {base_res['accuracy']:>14.1f}% | {base_res['tps']:>6.1f} t/s")
    print(f"{ft_res['model']:<30} | {ft_res['accuracy']:>14.1f}% | {ft_res['tps']:>6.1f} t/s")
    print("="*60)
