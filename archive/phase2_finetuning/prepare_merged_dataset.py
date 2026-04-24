import modal
import os
import json
import random
from pathlib import Path

image = modal.Image.debian_slim(python_version="3.11").pip_install("pyyaml")
app = modal.App("vlm-merged-prep")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, timeout=1200)
def merge_datasets():
    import yaml
    
    # 1. Convert NEW dataset (Electronic Detection)
    dataset_abs_base = Path("/data/Electronic Detection.yolo26")
    with open(dataset_abs_base / "data.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_names = config["names"]
    
    image_paths = sorted(list((dataset_abs_base / "train" / "images").glob("*.jpg")))
    
    new_samples = []
    for img_abs_path in image_paths:
        label_abs_path = dataset_abs_base / "train" / "labels" / (img_abs_path.stem + ".txt")
        if not label_abs_path.exists(): continue
        
        bboxes = []
        with open(label_abs_path, "r") as f:
            for line in f:
                parts = line.split()
                if not parts: continue
                cls_idx = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                label = class_names[cls_idx]
                bbox = [x-w/2, y-h/2, x+w/2, y+h/2]
                bboxes.append({"label": label, "bbox": bbox})
        
        if not bboxes: continue
        
        prompt = "Inspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        # Use ABSOLUTE paths
        img_full_path = str(img_abs_path)
        
        sample = {
            "messages": [
                {
                    "role": "user", 
                    "content": [
                        {"type": "image", "image": img_full_path},
                        {"type": "text", "text": prompt}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": json.dumps(bboxes)}
                    ]
                }
            ]
        }
        new_samples.append(sample)

    print(f"Processed {len(new_samples)} samples from NEW dataset.")

    # 2. Load OLD dataset (ElectroCom61) and fix paths to be absolute
    old_train_path = "/data/data/leap_electrocom_grounding_train.jsonl"
    old_samples = []
    with open(old_train_path, "r") as f:
        for line in f:
            s = json.loads(line)
            # Fix relative path to absolute
            img_rel = s["messages"][0]["content"][0]["image"]
            s["messages"][0]["content"][0]["image"] = str(Path("/data") / img_rel)
            old_samples.append(s)
    
    print(f"Loaded and fixed {len(old_samples)} samples from OLD dataset.")

    # 3. Merge and Shuffle
    merged_train = old_samples + new_samples
    random.shuffle(merged_train)
    
    # 4. Save Merged Dataset
    output_train_path = "/data/merged_grounding_train.jsonl"
    with open(output_train_path, "w") as f:
        for s in merged_train:
            f.write(json.dumps(s) + "\n")
            
    # 5. Save small test version for debugging
    small_test = old_samples[:5] + new_samples[:5]
    with open("/data/small_test.jsonl", "w") as f:
        for s in small_test:
            f.write(json.dumps(s) + "\n")

    volume.commit()
    print(f"Success! Created {output_train_path} and /data/small_test.jsonl")

@app.local_entrypoint()
def main():
    merge_datasets.remote()
