import modal
import json
from pathlib import Path

app = modal.App("verify-paths")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(volumes={"/data": volume})
def verify():
    merged_path = "/data/merged_grounding_train.jsonl"
    if not os.path.exists(merged_path):
        print("Merged file not found!")
        return

    with open(merged_path, "r") as f:
        samples = [json.loads(line) for line in f]
    
    print(f"Total samples in JSONL: {len(samples)}")
    
    missing_count = 0
    for i, s in enumerate(samples[:100]): # Check first 100
        # Extraction logic from leap-finetune: it usually joins base path with the 'image' field
        img_rel_path = s["messages"][0]["content"][0]["image"]
        img_abs_path = Path("/data") / img_rel_path
        if not img_abs_path.exists():
            if missing_count < 5:
                print(f"MISSING: {img_abs_path}")
            missing_count += 1
    
    print(f"Missing images in first 100 samples: {missing_count}")

import os
@app.local_entrypoint()
def main():
    verify.remote()
