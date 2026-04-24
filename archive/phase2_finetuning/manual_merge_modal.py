import modal
import os

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers>=4.45.0", "peat", "accelerate", "torchvision"
)
app = modal.App("manual-merge")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G", secrets=[modal.Secret.from_name("huggingface-secret")])
def merge():
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    from peft import PeftModel
    import torch
    
    base_model_id = "LiquidAI/LFM2.5-VL-450M"
    # Exact path found in list_outputs.py
    lora_path = "/data/outputs/electrocom-vlm-v2/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_a-20260424_003244/LFM2.5-VL-450M-vlm_sft-merged_gro-all-lr0.00015-w0p0-lora_a-e2s379-20260424_003244"
    output_path = "/data/outputs/merged_v2_final"
    
    print(f"Loading base model: {base_model_id}")
    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    base_model = Lfm2VlForConditionalGeneration.from_pretrained(
        base_model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    print(f"Loading LoRA adapters from: {lora_path}")
    model = PeftModel.from_pretrained(base_model, lora_path)
    
    print("Merging weights...")
    model = model.merge_and_unload()
    
    print(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path)
    processor.save_pretrained(output_path)
    
    volume.commit()
    print("✓ Merge and save successful!")

if __name__ == "__main__":
    with app.run():
        merge.remote()
