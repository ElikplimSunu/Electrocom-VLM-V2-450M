import modal
import os

# Define the image with all dependencies for llama.cpp conversion
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch",
        "transformers>=4.45.0",
        "gguf",
        "sentencepiece",
        "numpy<2",
        "accelerate"
    )
    .run_commands(
        "git clone https://github.com/ggml-org/llama.cpp /llama.cpp",
        "cd /llama.cpp && pip install -r requirements.txt"
    )
)

app = modal.App("vlm-v2-gguf-converter")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/mnt/data": volume}, timeout=1200)
def convert_model():
    import subprocess
    
    # Path to the final Phase 2 merged model
    source_path = "/mnt/data/outputs/electrocom-vlm-v2-final/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_a-20260424_004535/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_m-20260424_004535"
    output_path = "/mnt/data/electrocom-vlm-v2-f16.gguf"
    
    print(f"Starting conversion of {source_path} to {output_path}...")
    
    cmd = [
        "python3", "/llama.cpp/convert_hf_to_gguf.py",
        source_path,
        "--outfile", output_path,
        "--outtype", "f16"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Conversion failed!\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}")
        return False
    
    print(f"Conversion successful!")
    return True

@app.local_entrypoint()
def main():
    convert_model.remote()
