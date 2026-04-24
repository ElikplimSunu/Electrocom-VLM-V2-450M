import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
import os

def test_model(image_path, prompt):
    print(f"\nTesting image: {image_path}")
    print(f"Prompt: {prompt}")
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    image = Image.open(image_path).convert("RGB")
    
    # Load model and processor from Hugging Face
    model_id = "erikku-sama/lfm2-electronics-vlm"
    
    print("Loading model and processor...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, 
        trust_remote_code=True, 
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Prepare input
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    
    # Generate
    print("Generating response...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )
    
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"Response: {generated_text}")

if __name__ == "__main__":
    test_dir = "/Users/macbookpro/Documents/Coding/test-ai-model"
    
    # Test 1: Arduino Mega
    arduino_img = os.path.join(test_dir, "A000067_00.front_934x700.jpg")
    test_model(arduino_img, "What is this electronic component?")
    
    # Test 2: Potentiometer (assuming common name pattern or first match)
    # I'll look for a file that might be the potentiometer in the next step if the exact name isn't provided
    print("\nLooking for potentiometer image...")
    images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    pot_img = next((f for f in images if "pot" in f.lower()), None)
    
    if pot_img:
        test_model(os.path.join(test_dir, pot_img), "What is this electronic component?")
    else:
        print("Could not find an image with 'pot' in the name. Available images:", images)
