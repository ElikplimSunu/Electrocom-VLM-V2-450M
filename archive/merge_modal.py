import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "transformers>=4.45.0",
        "peft>=0.13.0",
        "torch>=2.4.0",
        "torchvision",     
        "pillow",          
        "huggingface_hub"
    )
)

app = modal.App("electronics-merge", image=image)

# ✅ ADDED: Connect back to your cloud hard drive where the trained files are
data_volume = modal.Volume.from_name("electronics-data", create_if_missing=True)

@app.function(
    gpu="A10G",
    timeout=60 * 30, # 30 mins
    secrets=[modal.Secret.from_name("huggingface-secret")],
    memory=32768,
    volumes={"/data": data_volume} # ✅ ADDED: Mount the hard drive
)
def merge_and_push():
    import os, torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    
    HF_TOKEN = os.environ["HF_TOKEN"]
    BASE_MODEL = "LiquidAI/LFM2-VL-450M"
    
    # ✅ CHANGED: Load directly from the Modal cloud drive instead of Hugging Face!
    LORA_MODEL = "/data/output/final_model" 
    
    MERGED_REPO = "erikku-sama/lfm2-electronics-merged"
    
    print("1. Loading base model...")
    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, 
        token=HF_TOKEN, 
        device_map="cpu", # Merge on CPU to avoid RAM fragmentation
        torch_dtype=torch.bfloat16
    )
    processor = AutoProcessor.from_pretrained(BASE_MODEL, token=HF_TOKEN)
    
    print("2. Applying your trained LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, LORA_MODEL, token=HF_TOKEN)
    
    print("3. Merging weights into a single solid model...")
    merged_model = model.merge_and_unload()
    
    print(f"4. Pushing merged model to Hugging Face ({MERGED_REPO})...")
    # This automatically creates the repo and uploads the full model
    merged_model.push_to_hub(MERGED_REPO, token=HF_TOKEN)
    processor.push_to_hub(MERGED_REPO, token=HF_TOKEN)
    
    print("✅ Done! Your full, merged model is now on Hugging Face.")

@app.local_entrypoint()
def main():
    merge_and_push.remote()