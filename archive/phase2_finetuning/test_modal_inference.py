import modal
from PIL import Image
import io
import os

# Use the same image as in the training setup
image = modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11").pip_install(
    "torch",
    "transformers>=4.45.0",
    "pillow",
    "accelerate",
    "sentencepiece"
)

app = modal.App("electronics-vlm-test")

@app.function(image=image, gpu="A10G")
def run_test(image_bytes, prompt):
    import torch
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from PIL import Image
    import io

    model_id = "erikku-sama/lfm2-electronics-vlm"
    
    print("Loading model and processor...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, 
        trust_remote_code=True, 
        torch_dtype=torch.float16
    ).to("cuda")
    
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
    
    print("Generating...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )
    
    result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return result

if __name__ == "__main__":
    arduino_path = "/Users/macbookpro/Documents/Coding/test-ai-model/A000067_00.front_934x700.jpg"
    pot_path = "/Users/macbookpro/Documents/Coding/test-ai-model/CTS_No_Load_Brass_Shaft__42709.jpg"
    
    with app.run():
        for path in [arduino_path, pot_path]:
            if os.path.exists(path):
                print(f"\nTesting: {path}")
                with open(path, "rb") as f:
                    image_bytes = f.read()
                
                response = run_test.remote(image_bytes, "What is this electronic component?")
                print(f"Response: {response}")
            else:
                print(f"File not found: {path}")
