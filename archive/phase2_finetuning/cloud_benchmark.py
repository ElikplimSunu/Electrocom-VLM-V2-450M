import modal
import os
import json
import time
from pathlib import Path

# Define the image with required dependencies
image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).apt_install(
    "git"
).pip_install(
    "torch",
    "torchvision",
    "transformers>=4.45.0",
    "pillow",
    "accelerate",
    "tqdm",
    "pyyaml"
).run_commands(
    "git clone https://github.com/Liquid4All/leap-finetune /leap-finetune",
    "cd /leap-finetune && pip install -e ."
)

app = modal.App("vlm-iou-benchmark")

@app.function(image=image, gpu="A10G", timeout=3600)
def run_iou_benchmark(test_samples, model_id, model_name):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    import io
    from tqdm import tqdm
    from leap_finetune.evaluation.metrics import score_grounding_iou
    
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    iou_scores = []
    
    for sample in tqdm(test_samples):
        img_bytes = sample["image_bytes"]
        prompt = sample["question"]
        ground_truth = sample["ground_truth"]
        
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Calculate grounding IoU using official leap metric
        # score_grounding_iou returns 1.0 if any pred overlaps any GT > threshold
        # We'll use the official logic but we can also calculate raw IoU
        score = score_grounding_iou(prediction, ground_truth, iou_threshold=0.5)
        iou_scores.append(score)
            
    avg_accuracy = (sum(iou_scores) / len(iou_scores)) * 100 if iou_scores else 0
    
    return {
        "model_name": model_name,
        "accuracy_iou_05": avg_accuracy,
        "raw_scores": iou_scores
    }

if __name__ == "__main__":
    # Prepare samples locally
    from pathlib import Path
    import yaml
    
    yolo_dir = Path("Electronic Detection.yolo26")
    with open(yolo_dir / "data.yaml", 'r') as f:
        data_config = yaml.safe_load(f)
    class_names = data_config['names']
    
    train_images = sorted(list((yolo_dir / "train" / "images").glob("*.jpg")))
    test_subset = train_images[-30:] # Use 30 images
    
    print(f"Preparing {len(test_subset)} samples for Modal...")
    samples = []
    for img_path in test_subset:
        label_path = yolo_dir / "train" / "labels" / (img_path.stem + ".txt")
        
        bboxes = []
        with open(label_path, "r") as f:
            for line in f:
                cls, x, y, w, h = map(float, line.split())
                x1, y1 = x - w/2, y - h/2
                x2, y2 = x + w/2, y + h/2
                bboxes.append({"label": class_names[int(cls)], "bbox": [x1, y1, x2, y2]})
        
        if not bboxes: continue
        
        with open(img_path, "rb") as f:
            img_bytes = f.read()
            
        prompt = "<image>\nInspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        samples.append({
            "image_bytes": img_bytes,
            "question": prompt,
            "ground_truth": json.dumps(bboxes)
        })
        
    with app.run():
        base_report = run_iou_benchmark.remote(samples, "LiquidAI/LFM2.5-VL-450M", "Base LFM2.5-VL-450M")
        ft_report = run_iou_benchmark.remote(samples, "erikku-sama/lfm2-electronics-vlm", "Electrocom VLM (Fine-tuned)")
        
        print("\n" + "="*60)
        print("OFFICIAL GROUNDING BENCHMARK (IoU > 0.5)")
        print("="*60)
        print(f"{'Model':<35} | {'Grounding Accuracy'}")
        print("-" * 60)
        print(f"{base_report['model_name']:<35} | {base_report['accuracy_iou_05']:>17.1f}%")
        print(f"{ft_report['model_name']:<35} | {ft_report['accuracy_iou_05']:>17.1f}%")
        print("="*60)
        
        with open("iou_benchmark_results.json", "w") as f:
            json.dump({"base": base_report, "fine_tuned": ft_report}, f, indent=2)
