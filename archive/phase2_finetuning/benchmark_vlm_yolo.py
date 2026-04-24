import os
import json
import torch
from pathlib import Path
from PIL import Image
import yaml
from typing import List, Dict, Any
import numpy as np
from tqdm import tqdm

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes."""
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    
    xi1 = max(x1, x3)
    yi1 = max(y1, y3)
    xi2 = min(x2, x4)
    yi2 = min(y2, y4)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x4 - x3) * (y4 - y3)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def benchmark():
    yolo_dir = Path("Electronic Detection.yolo26")
    data_yaml = yolo_dir / "data.yaml"
    
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    class_names = data_config['names']
    test_images_dir = yolo_dir / "test" / "images"
    test_labels_dir = yolo_dir / "test" / "labels"
    
    # Use Modal for inference since local setup is missing dependencies
    # We will create a Modal function for this
    import modal
    
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch", "transformers>=4.45.0", "pillow", "accelerate"
    )
    app = modal.App("vlm-benchmarking")
    
    @app.function(image=image, gpu="A10G")
    def run_inference(image_bytes, prompt):
        from transformers import AutoProcessor, AutoModelForVision2Seq
        import torch
        import io
        from PIL import Image
        
        model_id = "erikku-sama/lfm2-electronics-vlm"
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.float16
        ).to("cuda")
        
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=500)
        
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    image_files = list(test_images_dir.glob("*.jpg"))
    if not image_files:
        image_files = list(test_images_dir.glob("*.png"))
    
    print(f"Found {len(image_files)} test images.")
    
    results = []
    
    with app.run():
        for img_path in tqdm(image_files[:20]): # Test with 20 images first
            label_path = test_labels_dir / (img_path.stem + ".txt")
            if not label_path.exists():
                continue
                
            # Load ground truth
            gt_boxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    cls, x, y, w, h = map(float, line.split())
                    x1 = x - w/2
                    y1 = y - h/2
                    x2 = x + w/2
                    y2 = y + h/2
                    gt_boxes.append({"label": class_names[int(cls)], "bbox": [x1, y1, x2, y2]})
            
            # Run inference
            with open(img_path, "rb") as f:
                img_bytes = f.read()
            
            prompt = "Inspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
            response = run_inference.remote(img_bytes, prompt)
            
            try:
                # Clean up response if it contains text before/after JSON
                json_start = response.find("[")
                json_end = response.rfind("]") + 1
                pred_boxes = json.loads(response[json_start:json_end])
                results.append({"img": img_path.name, "gt": gt_boxes, "pred": pred_boxes})
            except Exception as e:
                print(f"Error parsing response for {img_path.name}: {e}")
                print(f"Raw response: {response}")

    # Calculate metrics (Simple version)
    iou_threshold = 0.5
    total_gt = 0
    total_pred = 0
    correct_pred = 0
    
    for res in results:
        total_gt += len(res['gt'])
        total_pred += len(res['pred'])
        
        matched_gt = set()
        for p in res['pred']:
            for i, g in enumerate(res['gt']):
                if i in matched_gt: continue
                if p['label'].lower() == g['label'].lower():
                    iou = calculate_iou(p['bbox'], g['bbox'])
                    if iou >= iou_threshold:
                        correct_pred += 1
                        matched_gt.add(i)
                        break
    
    precision = correct_pred / total_pred if total_pred > 0 else 0
    recall = correct_pred / total_gt if total_gt > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n--- Benchmark Results (IoU > {iou_threshold}) ---")
    print(f"Images tested: {len(results)}")
    print(f"Total Ground Truth Objects: {total_gt}")
    print(f"Total Predicted Objects: {total_pred}")
    print(f"Correct Predictions (TP): {correct_pred}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

if __name__ == "__main__":
    benchmark()
