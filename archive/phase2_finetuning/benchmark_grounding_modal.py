import modal
import os
import json
import time
from pathlib import Path

# Use the same image as training script which we know works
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

app = modal.App("electronics-grounding-benchmark")

@app.function(image=image, gpu="A10G", timeout=3600)
def run_benchmark(test_samples, model_id, model_name):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    import io
    from tqdm import tqdm
    import re
    import json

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
        """Extract all bboxes from text."""
        json_match = re.search(r"(\[.*\])", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                boxes = []
                for item in data:
                    if isinstance(item, dict) and "bbox" in item: boxes.append(item["bbox"])
                    elif isinstance(item, list) and len(item) == 4: boxes.append(item)
                return boxes
            except: pass
        pattern = r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]"
        matches = re.findall(pattern, text)
        return [[float(x) for x in m] for m in matches]

    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    total_gt = 0
    total_hits = 0
    
    print(f"Starting {model_name} evaluation...")
    for i, sample in enumerate(test_samples):
        img_bytes = sample["image_bytes"]
        prompt = sample["question"]
        gt_boxes = json.loads(sample["ground_truth"])
        
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        pred_boxes = parse_bboxes(prediction)
        
        sample_hits = 0
        sample_gt = len(gt_boxes)
        
        for gt in gt_boxes:
            total_gt += 1
            gt_bbox = gt["bbox"]
            best_iou = 0
            if pred_boxes:
                for pb in pred_boxes:
                    iou = compute_iou(pb, gt_bbox)
                    best_iou = max(best_iou, iou)
            if best_iou >= 0.5:
                total_hits += 1
                sample_hits += 1
        
        if i % 5 == 0:
            print(f"\nExample {i} | Image: {sample['image_name']}")
            print(f"GT: {gt_boxes[0]['label']} at {gt_boxes[0]['bbox']}")
            print(f"Pred: {prediction[:150]}...")
            print(f"Sample Recall: {sample_hits}/{sample_gt}")
            
    return (total_hits / total_gt * 100) if total_gt > 0 else 0

if __name__ == "__main__":
    from pathlib import Path
    import yaml
    
    yolo_dir = Path("Electronic Detection.yolo26")
    with open(yolo_dir / "data.yaml", 'r') as f:
        data_config = yaml.safe_load(f)
    class_names = data_config['names']
    
    train_images = sorted(list((yolo_dir / "train" / "images").glob("*.jpg")))
    test_subset = train_images[-20:] # Test with 20 images
    
    print(f"Preparing {len(test_subset)} samples for Modal...")
    samples = []
    for img_path in test_subset:
        label_path = yolo_dir / "train" / "labels" / (img_path.stem + ".txt")
        bboxes = []
        with open(label_path, "r") as f:
            for line in f:
                cls, x, y, w, h = map(float, line.split())
                bboxes.append({"label": class_names[int(cls)], "bbox": [x-w/2, y-h/2, x+w/2, y+h/2]})
        if not bboxes: continue
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        samples.append({
            "image_name": img_path.name,
            "image_bytes": img_bytes,
            "question": "<image>\nInspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1.",
            "ground_truth": json.dumps(bboxes)
        })
        
    with app.run():
        print("--- BENCHMARK START ---")
        base_acc = run_benchmark.remote(samples, "LiquidAI/LFM2.5-VL-450M", "Base Model")
        ft_acc = run_benchmark.remote(samples, "erikku-sama/lfm2-electronics-vlm", "Fine-tuned Model")
        
        print(f"\n" + "="*40)
        print(f"FINAL GROUNDING RECALL (IoU > 0.5)")
        print(f"="*40)
        print(f"Base LFM 450M: {base_acc:.1f}%")
        print(f"Fine-tuned VLM: {ft_acc:.1f}%")
        print(f"="*40)
