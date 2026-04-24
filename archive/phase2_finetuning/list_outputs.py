import modal
import os
app = modal.App("list-outputs")
volume = modal.Volume.from_name("electrocom-vlm")
@app.function(volumes={"/data": volume})
def list_files():
    base = "/data/outputs/electrocom-vlm-v2/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_a-20260424_003244"
    if not os.path.exists(base):
        print(f"Base not found: {base}")
        return
    for root, dirs, files in os.walk(base):
        print(f"\n📁 {root}")
        for f in files:
            size = os.path.getsize(os.path.join(root, f))
            print(f"  📄 {f} ({size/1024/1024:.2f} MB)")
@app.local_entrypoint()
def main():
    list_files.remote()
