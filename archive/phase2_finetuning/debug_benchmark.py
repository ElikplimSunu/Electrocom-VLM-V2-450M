import modal
import os
import json
import time
from pathlib import Path

image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).pip_install(
    "torch",
    "torchvision",
    "transformers>=4.45.0",
    "pillow",
    "accelerate",
    "tqdm",
    "pyyaml"
)

app = modal.App("vlm-debug-benchmark")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(image=image, volumes={"/data": volume}, gpu="A10G")
def run_debug(num_samples=2):
    from transformers import AutoProcessor, Lfm2VlForConditionalGeneration
    import torch
    from PIL import Image
    import io
    from pathlib import Path
    import yaml

    dataset_base = Path("/data/Electronic Detection.yolo26")
    with open(dataset_base / "data.yaml", "r") as f:
        config = yaml.safe_load(f)
    class_names = config["names"]
    
    image_paths = sorted(list((dataset_base / "train" / "images").glob("*.jpg")))
    test_subset = image_paths[-num_samples:]
    
    model_id = "erikku-sama/lfm2-electronics-vlm"
    print(f"Loading {model_id}...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Lfm2VlForConditionalGeneration.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda")
    
    for img_path in test_subset:
        # Inference with CHAT TEMPLATE
        img = Image.open(img_path).convert("RGB")
        prompt = "Inspect the image and detect all electronic components.\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
        
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=input_text, images=img, return_tensors="pt").to("cuda")
        
        print(f"\n--- DEBUG: {img_path.name} ---")
        print(f"FORMATTED PROMPT: {input_text}")
        
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=512,
                do_sample=False, # Make it deterministic
                temperature=0.1,
                top_p=0.1
            )
        
        # Only decode the NEW tokens
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        print(f"CLEAN PREDICTION: {prediction}")

if __name__ == "__main__":
    with app.run():
        run_debug.remote()
