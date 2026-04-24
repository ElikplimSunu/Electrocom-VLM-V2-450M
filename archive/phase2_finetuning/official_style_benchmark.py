import modal
import os
import json
import time
from pathlib import Path

# Build image with necessary dependencies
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

app = modal.App("vlm-final-benchmark")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", timeout=3600)
def run_benchmark(model_id, model_name, num_samples=30):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    import io
    from tqdm import tqdm
    import yaml
    import re

    # 1. Helper Functions
    def compute_iou(box_a, box_b):
        """Calculate IoU between two [x1, y1, x2, y2] boxes."""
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
        """Extract JSON boxes from model output."""
        json_match = re.search(r"(\[.*\])", text, re.DOTALL)
        if not json_match: return []
        try:
            data = json.loads(json_match.group(1))
            boxes = []
            for item in data:
                if isinstance(item, dict) and "bbox" in item:
                    boxes.append({"label": str(item.get("label", "unknown")), "bbox": item["bbox"]})
                elif isinstance(item, list) and len(item) == 4:
                    boxes.append({"label": "unknown", "bbox": item})
            return boxes
        except: return []

    # 2. Setup Data
    dataset_base = Path("/data/Electronic Detection.yolo26")
    if not dataset_base.exists():
        return {"error": f"Dataset not found at {dataset_base}"}
        
    with open(dataset_base / "data.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_names = config["names"]
    
    image_paths = sorted(list((dataset_base / "train" / "images").glob("*.jpg")))
    test_subset = image_paths[-num_samples:]
    
    # 3. Load Model
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    # 4. Metrics Tracking
    total_objects = 0
    hits_iou_05 = 0
    total_tokens = 0
    total_time = 0
    
    class_stats = {name: {"total": 0, "hits": 0} for name in class_names}
    
    print(f"Benchmarking...")
    for img_path in tqdm(test_subset):
        label_path = dataset_base / "train" / "labels" / (img_path.stem + ".txt")
        
        # Ground Truth
        gt_objects = []
        if not label_path.exists(): continue
        with open(label_path, "r") as f:
            for line in f:
                parts = line.split()
                if not parts: continue
                cls_idx = int(parts[0])
                if cls_idx >= len(class_names): continue
                x, y, w, h = map(float, parts[1:])
                label = class_names[cls_idx]
                bbox = [x-w/2, y-h/2, x+w/2, y+h/2]
                gt_objects.append({"label": label, "bbox": bbox})
                class_stats[label]["total"] += 1
                total_objects += 1
        
        # Inference
        img = Image.open(img_path).convert("RGB")
        prompt = "<image>\nInspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
        
        start = time.time()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        duration = time.time() - start
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        pred_objects = parse_bboxes(prediction)
        
        total_tokens += len(generated_ids[0])
        total_time += duration
        
        # Calculate Hits (per object recall)
        for gt in gt_objects:
            best_iou = 0
            for pred in pred_objects:
                if pred["label"].lower() == gt["label"].lower() or pred["label"] == "unknown":
                    best_iou = max(best_iou, compute_iou(pred["bbox"], gt["bbox"]))
            
            if best_iou >= 0.5:
                hits_iou_05 += 1
                class_stats[gt["label"]]["hits"] += 1

    avg_accuracy = (hits_iou_05 / total_objects * 100) if total_objects > 0 else 0
    avg_tps = total_tokens / total_time if total_time > 0 else 0
    
    return {
        "model": model_name,
        "accuracy": avg_accuracy,
        "tps": avg_tps,
        "class_stats": class_stats
    }

@app.local_entrypoint()
def main():
    print("--- STARTING OFFICIAL STYLE EVALUATION ON MODAL ---")
    
    # 1. Base Model Baseline
    base_res = run_benchmark.remote("LiquidAI/LFM2.5-VL-450M", "Base LFM 450M")
    
    # 2. Fine-tuned Model
    ft_res = run_benchmark.remote("erikku-sama/lfm2-electronics-vlm", "Fine-tuned VLM")
    
    if "error" in base_res or "error" in ft_res:
        print(f"Error: {base_res.get('error') or ft_res.get('error')}")
        return

    print("\n" + "="*60)
    print("MODAL CLOUD BENCHMARK: ELECTRONICS GROUNDING")
    print("="*60)
    print(f"{'Model':<30} | {'Recall (IoU>0.5)':<15} | {'Speed'}")
    print("-" * 60)
    print(f"{base_res['model']:<30} | {base_res['accuracy']:>14.1f}% | {base_res['tps']:>6.1f} t/s")
    print(f"{ft_res['model']:<30} | {ft_res['accuracy']:>14.1f}% | {ft_res['tps']:>6.1f} t/s")
    print("="*60)
    
    print("\nPer-Class Recall (Fine-tuned):")
    for cls, stats in ft_res["class_stats"].items():
        if stats["total"] > 0:
            acc = (stats["hits"] / stats["total"] * 100)
            print(f"- {cls:<20}: {acc:>5.1f}% ({stats['hits']}/{stats['total']})")
