import modal
import os
import json
import time
from pathlib import Path

image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).pip_install(
    "torch", "torchvision", "transformers>=4.45.0", "pillow", "accelerate", "tqdm", "pyyaml"
)

app = modal.App("vlm-v2-final-benchmark")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", timeout=3600)
def run_eval(model_path, model_name, is_hub=False):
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
            return [item for item in data if isinstance(item, dict) and "bbox" in item]
        except: return []

    # Load test set (created in previous steps)
    samples = []
    with open("/data/electronic_detection_test.jsonl", "r") as f:
        for line in f:
            samples.append(json.loads(line))
            
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_path if not is_hub else model_path, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    total_objects = 0
    hits_iou_05 = 0
    
    for sample in tqdm(samples):
        img_path = Path("/data") / Path(sample["image"]).name
        if not img_path.exists(): img_path = Path("/data") / sample["image"]
        
        gt_objects = json.loads(sample["conversations"][1]["value"])
        prompt = sample["conversations"][0]["value"].replace("<image>\n", "")
        
        img = Image.open(img_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=input_text, images=img, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
        
        new_tokens = generated_ids[0][len(inputs.input_ids[0]):]
        prediction = processor.batch_decode([new_tokens], skip_special_tokens=True)[0]
        pred_objects = parse_bboxes(prediction)
        
        for gt in gt_objects:
            total_objects += 1
            best_iou = 0
            for pred in pred_objects:
                if pred["label"].lower() == gt["label"].lower():
                    best_iou = max(best_iou, compute_iou(pred["bbox"], gt["bbox"]))
            if best_iou >= 0.5:
                hits_iou_05 += 1

    return {"name": model_name, "accuracy": (hits_iou_05 / total_objects * 100) if total_objects > 0 else 0}

@app.local_entrypoint()
def main():
    # 1. Base Model
    base_res = run_eval.remote("LiquidAI/LFM2.5-VL-450M", "Base LFM 450M", is_hub=True)
    
    # 2. Phase 1 Model (ElectroCom61 only)
    v1_res = run_eval.remote("erikku-sama/lfm2-electronics-vlm", "Fine-tuned V1", is_hub=True)
    
    # 3. Phase 2 Model (Merged Dataset) - Point to the new merged_v2 folder
    # Note: Using the raw merged folder from the successful Phase 2 run
    v2_path = "/data/outputs/electrocom-vlm-v2-final/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_a-20260424_004535/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_m-20260424_004535"
    v2_res = run_eval.remote(v2_path, "Fine-tuned V2 (Merged)")
    
    print("\n" + "="*60)
    print("FINAL PROGRESS REPORT: GROUNDING RECALL (IoU > 0.5)")
    print("="*60)
    print(f"{base_res['name']:<30} | {base_res['accuracy']:>15.1f}%")
    print(f"{v1_res['name']:<30} | {v1_res['accuracy']:>15.1f}%")
    print(f"{v2_res['name']:<30} | {v2_res['accuracy']:>15.1f}%")
    print("="*60)
