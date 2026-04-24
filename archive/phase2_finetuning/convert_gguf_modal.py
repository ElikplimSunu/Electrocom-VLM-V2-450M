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

app = modal.App("vlm-gguf-converter")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/mnt/data": volume}, timeout=1200)
def convert_model(model_path_in_vol="outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347", output_filename="electrocom-vlm-finetuned-f16.gguf"):
    import subprocess
    
    source_path = f"/mnt/data/{model_path_in_vol}"
    output_path = f"/mnt/data/{output_filename}"
    
    print(f"Starting conversion of {source_path} to {output_path}...")
    
    # Run the llama.cpp conversion script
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
    
    print(f"Conversion successful: {result.stdout}")
    return True

if __name__ == "__main__":
    # This path is relative to the root of the volume
    # Based on our previous 'modal volume ls', the files are in:
    # outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347
    
    model_dir = "outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347"
    output_name = "electrocom-vlm-finetuned-f16.gguf"
    
    with app.run():
        success = convert_model.remote(model_dir, output_name)
        if success:
            print(f"\nModel converted! You can now download it with:")
            print(f"modal volume get electrocom-vlm {output_name} .")
