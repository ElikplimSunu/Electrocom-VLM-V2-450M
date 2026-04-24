import modal
app = modal.App("peek-data")
volume = modal.Volume.from_name("electrocom-vlm")
@app.function(volumes={"/data": volume})
def peek():
    with open("/data/data/leap_electrocom_grounding_train.jsonl", "r") as f:
        print(f"OLD DATA FIRST LINE:\n{f.readline()}")
    if os.path.exists("/data/merged_grounding_train.jsonl"):
        with open("/data/merged_grounding_train.jsonl", "r") as f:
            print(f"MERGED DATA FIRST LINE:\n{f.readline()}")
import os
@app.local_entrypoint()
def main():
    peek.remote()
