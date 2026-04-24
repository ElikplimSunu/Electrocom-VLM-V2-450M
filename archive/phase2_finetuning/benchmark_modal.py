import modal
import os
import json
import time
from pathlib import Path

# Define the image with required dependencies
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "torchvision",
    "transformers>=4.45.0",
    "pillow",
    "accelerate",
    "tqdm"
)

app = modal.App("electronics-vlm-benchmark")

@app.function(image=image, gpu="A10G", timeout=3600)
def run_benchmark_on_modal(test_samples, model_id, model_name):
    from transformers import AutoProcessor, AutoModelForCausalLM
    import torch
    from PIL import Image
    import io
    from tqdm import tqdm

    print(f"Loading {model_name} ({model_id})...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True, 
        torch_dtype=torch.float16
    ).to("cuda")
    
    results = []
    correct = 0
    total_tok_per_sec = 0
    
    print(f"Starting evaluation on {len(test_samples)} images...")
    for sample in tqdm(test_samples):
        img_bytes = sample["image_bytes"]
        prompt = sample["question"]
        gt = sample["ground_truth"].lower()
        
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
        
        start_time = time.time()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=64)
        end_time = time.time()
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        duration = end_time - start_time
        
        # Metrics
        pred_lower = prediction.lower()
        gt_classes = [c.strip() for c in gt.split(",")]
        is_correct = all(cls in pred_lower for cls in gt_classes)
        
        if is_correct:
            correct += 1
            
        tokens = len(prediction.split())
        tps = tokens / duration if duration > 0 else 0
        total_tok_per_sec += tps
        
        results.append({
            "image": sample["image_name"],
            "ground_truth": gt,
            "prediction": prediction,
            "correct": is_correct,
            "tps": tps
        })
        
    accuracy = (correct / len(test_samples)) * 100
    avg_tps = total_tok_per_sec / len(test_samples)
    
    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "avg_tps": avg_tps,
        "results": results
    }

if __name__ == "__main__":
    benchmark_dir = Path("benchmarks/electronic_detection")
    with open(benchmark_dir / "annotations.json", "r") as f:
        annotations = json.load(f)
    
    # Prepare samples with image bytes for transport to Modal
    print("Preparing images for benchmark...")
    test_samples = []
    for entry in annotations[:25]: # Use 25 images for a solid benchmark
        img_path = benchmark_dir / "images" / entry["image"]
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        
        test_samples.append({
            "image_name": entry["image"],
            "image_bytes": img_bytes,
            "question": entry["question"],
            "ground_truth": entry["ground_truth"]
        })
    
    with app.run():
        # 1. Benchmark Base Model
        base_report = run_benchmark_on_modal.remote(
            test_samples, 
            "LiquidAI/LFM2.5-VL-450M", 
            "Base LFM2.5-VL-450M"
        )
        
        # 2. Benchmark Fine-tuned Model
        ft_report = run_benchmark_on_modal.remote(
            test_samples, 
            "erikku-sama/lfm2-electronics-vlm", 
            "Electrocom VLM (Fine-tuned)"
        )
        
        # Display Summary
        print("\n" + "="*50)
        print("MODAL BENCHMARK REPORT: ELECTRONIC DETECTION")
        print("="*50)
        print(f"{'Metric':<25} | {'Base Model':<10} | {'Fine-tuned'}")
        print("-" * 55)
        print(f"{'Accuracy (%)':<25} | {base_report['accuracy']:<10.1f} | {ft_report['accuracy']:.1f}%")
        print(f"{'Avg Speed (tok/s)':<25} | {base_report['avg_tps']:<10.2f} | {ft_report['avg_tps']:.2f}")
        print("="*50)
        
        with open("modal_benchmark_results.json", "w") as f:
            json.dump({
                "base": base_report,
                "fine_tuned": ft_report
            }, f, indent=2)
        print("\nDetailed results saved to modal_benchmark_results.json")
