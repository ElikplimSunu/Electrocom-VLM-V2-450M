import modal
import json
import os
from pathlib import Path

app = modal.App("verify-eval")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(volumes={"/data": volume})
def verify():
    eval_path = "/data/data/leap_electrocom_grounding_eval.jsonl"
    if not os.path.exists(eval_path):
        print(f"EVAL MISSING: {eval_path}")
        # Check alternative path
        alt_path = "/data/leap_electrocom_grounding_eval.jsonl"
        if os.path.exists(alt_path):
            print(f"FOUND AT ALT PATH: {alt_path}")
        return

    with open(eval_path, "r") as f:
        first_line = f.readline()
        print(f"EVAL FIRST LINE: {first_line[:200]}...")

@app.local_entrypoint()
def main():
    verify.remote()
