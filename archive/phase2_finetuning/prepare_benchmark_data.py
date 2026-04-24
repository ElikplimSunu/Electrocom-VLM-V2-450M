import modal
import os
import json
from pathlib import Path

# Fix: Add pyyaml to the image dependencies
image = modal.Image.debian_slim(python_version="3.11").pip_install("pyyaml")

app = modal.App("vlm-benchmark-prep")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume})
def prepare_data():
    import yaml
    dataset_base = Path("/data/Electronic Detection.yolo26")
    if not dataset_base.exists():
        print(f"Error: Dataset not found at {dataset_base}")
        return

    with open(dataset_base / "data.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_names = config["names"]
    
    image_paths = sorted(list((dataset_base / "train" / "images").glob("*.jpg")))
    # We take the last 50 images for consistency
    test_subset = image_paths[-50:]
    
    samples = []
    for img_path in test_subset:
        label_path = dataset_base / "train" / "labels" / (img_path.stem + ".txt")
        if not label_path.exists(): continue
        
        bboxes = []
        with open(label_path, "r") as f:
            for line in f:
                parts = line.split()
                if not parts: continue
                cls_idx = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                label = class_names[cls_idx]
                bbox = [x-w/2, y-h/2, x+w/2, y+h/2]
                bboxes.append({"label": label, "bbox": bbox})
        
        if not bboxes: continue
        
        # EXACT SAME PROMPT AS TRAINING
        prompt = "Inspect the image and detect all electronic components."
        prompt += "\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        # FORMAT: Conversations (ShareGPT style)
        sample = {
            "image": str(img_path),
            "conversations": [
                {"from": "human", "value": f"<image>\n{prompt}"},
                {"from": "gpt", "value": json.dumps(bboxes)}
            ]
        }
        samples.append(sample)

    output_path = "/data/electronic_detection_test.jsonl"
    with open(output_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
            
    volume.commit()
    print(f"Successfully created {output_path} with {len(samples)} samples.")

@app.local_entrypoint()
def main():
    prepare_data.remote()
