import json
import subprocess
import time
from pathlib import Path
from tqdm import tqdm

def run_inference(image_path, prompt, model, mmproj):
    """Run inference using llama-mtmd-cli."""
    cmd = [
        "llama-mtmd-cli",
        "--model", model,
        "--mmproj", mmproj,
        "--image", str(image_path),
        "-p", prompt,
        "--ctx-size", "8192",
        "--temp", "0.1",
        "--top-k", "50",
        "--top-p", "0.1",
        "--repeat-penalty", "1.05",
        "-n", "64",
        "--log-disable"
    ]
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()
    
    duration = end_time - start_time
    output = result.stdout.strip()
    
    # Simple token count estimation (output length / 4)
    tokens = len(output.split())
    tok_per_sec = tokens / duration if duration > 0 else 0
    
    return output, tok_per_sec

def evaluate_model(model_path, mmproj_path, annotations, dataset_dir, model_name):
    print(f"\n--- Evaluating {model_name} ---")
    results = []
    correct = 0
    total_tok_per_sec = 0
    
    for entry in tqdm(annotations):
        image_path = dataset_dir / "images" / entry["image"]
        prediction, tps = run_inference(image_path, entry["question"], model_path, mmproj_path)
        
        gt = entry["ground_truth"].lower()
        pred = prediction.lower()
        
        # Check if the ground truth class is mentioned in the prediction
        # We handle multi-class by checking if all GT classes are present
        gt_classes = [c.strip() for c in gt.split(",")]
        is_correct = all(cls in pred for cls in gt_classes)
        
        if is_correct:
            correct += 1
            
        total_tok_per_sec += tps
        results.append({
            "image": entry["image"],
            "ground_truth": gt,
            "prediction": prediction,
            "correct": is_correct,
            "tps": tps
        })
        
    accuracy = (correct / len(annotations)) * 100
    avg_tps = total_tok_per_sec / len(annotations)
    
    return {
        "accuracy": accuracy,
        "avg_tps": avg_tps,
        "detailed_results": results
    }

if __name__ == "__main__":
    benchmark_dir = Path("benchmarks/electronic_detection")
    with open(benchmark_dir / "annotations.json", "r") as f:
        annotations = json.load(f)
    
    # Paths
    mmproj = "mmproj-LFM2.5-VL-450m-F16.gguf"
    base_model = "LFM2.5-VL-450M-Q4_0.gguf"
    finetuned_model = "electrocom-vlm-finetuned-f16.gguf"
    
    # Run evaluations (subset of 20 for speed in this test)
    test_subset = annotations[:20]
    
    base_results = evaluate_model(base_model, mmproj, test_subset, benchmark_dir, "Base LFM2.5-VL-450M")
    ft_results = evaluate_model(finetuned_model, mmproj, test_subset, benchmark_dir, "Electrocom VLM (Fine-tuned)")
    
    print("\n" + "="*40)
    print("FINAL BENCHMARK COMPARISON")
    print("="*40)
    print(f"{'Metric':<20} | {'Base Model':<15} | {'Fine-tuned':<15}")
    print("-" * 55)
    print(f"{'Accuracy (%)':<20} | {base_results['accuracy']:<15.1f} | {ft_results['accuracy']:<15.1f}")
    print(f"{'Speed (tok/s)':<20} | {base_results['avg_tps']:<15.2f} | {ft_results['avg_tps']:<15.2f}")
    print("="*40)
    
    with open("full_benchmark_report.json", "w") as f:
        json.dump({
            "base": base_results,
            "fine_tuned": ft_results
        }, f, indent=2)
