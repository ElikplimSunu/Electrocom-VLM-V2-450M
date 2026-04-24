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
    "tqdm"
)

app = modal.App("vlm-official-benchmark-run")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", timeout=3600)
def run_eval(model_id, model_name):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    from tqdm import tqdm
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

    # Load JSONL samples
    samples = []
    with open("/data/electronic_detection_test.jsonl", "r") as f:
        for line in f:
            samples.append(json.loads(line))
            
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    total_objects = 0
    hits_iou_05 = 0
    total_tokens = 0
    total_time = 0
    
    print(f"Benchmarking {len(samples)} samples...")
    for sample in tqdm(samples):
        img_path = sample["image"]
        # The JSONL holds local paths like 'Electronic Detection.yolo26/train/images/...'
        # We need to map them to Modal paths: '/data/Electronic Detection.yolo26/train/images/...'
        modal_img_path = Path("/data") / Path(img_path).name # Try direct filename match in root first
        if not modal_img_path.exists():
            # Fallback to reconstructing relative path
            modal_img_path = Path("/data") / img_path
            
        if not modal_img_path.exists():
            print(f"Error: Image not found at {modal_img_path}")
            continue

        gt_objects = json.loads(sample["conversations"][1]["value"])
        prompt = sample["conversations"][0]["value"].replace("<image>\n", "")
        
        img = Image.open(modal_img_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=input_text, images=img, return_tensors="pt").to("cuda")
        
        start = time.time()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        duration = time.time() - start
        
        new_tokens = generated_ids[0][len(inputs.input_ids[0]):]
        prediction = processor.batch_decode([new_tokens], skip_special_tokens=True)[0]
        pred_objects = parse_bboxes(prediction)
        
        total_tokens += len(new_tokens)
        total_time += duration
        
        for gt in gt_objects:
            total_objects += 1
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
    base_res = run_eval.remote("LiquidAI/LFM2.5-VL-450M", "Base LFM 450M")
    ft_res = run_eval.remote("erikku-sama/lfm2-electronics-vlm", "Fine-tuned VLM")
    
    print("\n" + "="*60)
    print("FINAL ALIGNED BENCHMARK: ELECTRONICS GROUNDING")
    print("="*60)
    print(f"{'Model':<30} | {'Recall (IoU>0.5)':<15} | {'Speed'}")
    print("-" * 60)
    print(f"{base_res['model']:<30} | {base_res['accuracy']:>14.1f}% | {base_res['tps']:>6.1f} t/s")
    print(f"{ft_res['model']:<30} | {ft_res['accuracy']:>14.1f}% | {ft_res['tps']:>6.1f} t/s")
    print("="*60)
