#!/usr/bin/env python3
"""
Test ElectroCom61 fine-tuned model using PyTorch/Transformers.
This is the recommended approach for testing fine-tuned LFM2.5-VL models.
"""

import argparse
import sys
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor


def test_model(model_path: str, image_path: str, task: str = "grounding"):
    """Test the fine-tuned model on an image."""
    
    # Check if files exist
    if not Path(model_path).exists():
        print(f"❌ Error: Model not found at {model_path}")
        print("\nDownload the model first:")
        print("  modal volume get electrocom-vlm /data/outputs ./electrocom-vlm-outputs")
        sys.exit(1)
    
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found at {image_path}")
        sys.exit(1)
    
    print("=" * 80)
    print("ElectroCom61 Fine-tuned Model Test (PyTorch)")
    print("=" * 80)
    print(f"Model: {model_path}")
    print(f"Image: {Path(image_path).name}")
    print(f"Task:  {task}")
    print()
    
    # Load model and processor
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device
    )
    
    # Use base model's processor
    processor = AutoProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")
    
    print("✓ Model loaded")
    print()
    
    # Load image
    image = Image.open(image_path)
    print(f"Image size: {image.size}")
    print()
    
    # Prepare prompt based on task
    prompts = {
        "grounding": "Locate the electronic component in this image. Provide the bounding box coordinates.",
        "identify": "What type of electronic component is this?",
        "caption": "Describe the electronic component in this image in detail.",
        "vqa": "What electronic component is shown in this image? Describe its characteristics and typical applications."
    }
    
    if task not in prompts:
        print(f"❌ Unknown task: {task}")
        print(f"Available tasks: {', '.join(prompts.keys())}")
        sys.exit(1)
    
    prompt = prompts[task]
    
    # Format with chat template
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant specialized in detecting and identifying electronic components."
        },
        {
            "role": "user",
            "content": f"<image>\n{prompt}"
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    
    print("Running inference...")
    print(f"Prompt: {prompt}")
    print()
    
    # Prepare inputs
    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=True,
            top_p=0.9
        )
    
    # Decode
    result = processor.decode(outputs[0], skip_special_tokens=True)
    
    # Extract assistant response
    if "<|im_start|>assistant" in result:
        result = result.split("<|im_start|>assistant")[-1].strip()
    if "<|im_end|>" in result:
        result = result.split("<|im_end|>")[0].strip()
    
    print("=" * 80)
    print("Result:")
    print("=" * 80)
    print(result)
    print()
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Test ElectroCom61 fine-tuned model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test grounding task
  python test_electrocom_pytorch.py \\
    ./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347 \\
    ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \\
    --task grounding
  
  # Test identification
  python test_electrocom_pytorch.py \\
    ./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347 \\
    ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \\
    --task identify
        """
    )
    
    parser.add_argument(
        "model_path",
        help="Path to fine-tuned model directory"
    )
    parser.add_argument(
        "image_path",
        help="Path to test image"
    )
    parser.add_argument(
        "--task",
        choices=["grounding", "identify", "caption", "vqa"],
        default="grounding",
        help="Task type (default: grounding)"
    )
    
    args = parser.parse_args()
    
    test_model(args.model_path, args.image_path, args.task)


if __name__ == "__main__":
    main()
