import modal
import json
import random
from pathlib import Path

app = modal.App("test-small-merged")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(volumes={"/data": volume})
def create_small():
    with open("/data/data/leap_electrocom_grounding_train.jsonl", "r") as f:
        old = [json.loads(f.readline()) for _ in range(5)]
    
    with open("/data/merged_grounding_train.jsonl", "r") as f:
        # Skip until we find a new sample (image path contains Electronic Detection)
        new = []
        for line in f:
            s = json.loads(line)
            if "Electronic Detection" in s["messages"][0]["content"][0]["image"]:
                new.append(s)
            if len(new) == 5: break
            
    small = old + new
    with open("/data/small_test.jsonl", "w") as f:
        for s in small:
            f.write(json.dumps(s) + "\n")
    volume.commit()
    print("Created /data/small_test.jsonl")

@app.local_entrypoint()
def main():
    create_small.remote()
