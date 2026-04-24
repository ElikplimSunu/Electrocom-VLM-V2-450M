"""
Example inference script for the fine-tuned LFM2.5-VL-450M model.
This shows how to use the model directly with transformers before converting to GGUF.
"""
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import json
import argparse


def load_model(model_path: str, device: str = "cuda"):
    """Load the fine-tuned model and processor."""
    print(f"Loading model from {model_path}...")
    
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    
    print("✓ Model loaded successfully")
    return model, processor


def detect_components(model, processor, image_path: str, device: str = "cuda"):
    """
    Detect electronic components in an image.
    
    Args:
        model: The fine-tuned model
        processor: The model processor
        image_path: Path to the image
        device: Device to run inference on
    
    Returns:
        List of detected components with bounding boxes
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Prepare prompt
    prompt = (
        "Inspect the image and detect all electronic components. "
        "Provide result as a valid JSON:\n"
        "[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\n"
        "Coordinates must be normalized to 0-1."
    )
    
    # Prepare inputs
    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    print("Running inference...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False
        )
    
    # Decode output
    response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    
    # Extract JSON from response
    try:
        # Find JSON array in response
        start_idx = response.find('[')
        end_idx = response.rfind(']') + 1
        
        if start_idx != -1 and end_idx > start_idx:
            json_str = response[start_idx:end_idx]
            detections = json.loads(json_str)
            return detections
        else:
            print("Warning: Could not find JSON in response")
            return []
            
    except json.JSONDecodeError as e:
        print(f"Warning: Could not parse JSON: {e}")
        print(f"Raw response: {response}")
        return []


def answer_question(model, processor, image_path: str, question: str, device: str = "cuda"):
    """
    Answer a question about an image.
    
    Args:
        model: The fine-tuned model
        processor: The model processor
        image_path: Path to the image
        question: Question to ask
        device: Device to run inference on
    
    Returns:
        Answer string
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Prepare inputs
    inputs = processor(
        text=question,
        images=image,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    print("Running inference...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.1,
            do_sample=False
        )
    
    # Decode output
    response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    return response


def generate_caption(model, processor, image_path: str, device: str = "cuda"):
    """
    Generate a caption for an image.
    
    Args:
        model: The fine-tuned model
        processor: The model processor
        image_path: Path to the image
        device: Device to run inference on
    
    Returns:
        Caption string
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Prepare prompt
    prompt = "Describe the electronic components visible in this image."
    
    # Prepare inputs
    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    ).to(device)
    
    # Generate
    print("Running inference...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.3,
            do_sample=True
        )
    
    # Decode output
    response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    return response


def visualize_detections(image_path: str, detections: list, output_path: str = None):
    """
    Visualize detections on the image.
    
    Args:
        image_path: Path to the image
        detections: List of detections with bounding boxes
        output_path: Path to save the visualization (optional)
    """
    try:
        from PIL import ImageDraw, ImageFont
    except ImportError:
        print("PIL not available for visualization")
        return
    
    # Load image
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    
    # Get image dimensions
    width, height = image.size
    
    # Draw bounding boxes
    for det in detections:
        label = det["label"]
        bbox = det["bbox"]
        
        # Convert normalized coordinates to pixel coordinates
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        
        # Draw rectangle
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        
        # Draw label
        draw.text((x1, y1 - 10), label, fill="red")
    
    # Save or show
    if output_path:
        image.save(output_path)
        print(f"✓ Visualization saved to {output_path}")
    else:
        image.show()


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with fine-tuned LFM2.5-VL-450M model"
    )
    
    parser.add_argument("model_path", help="Path to fine-tuned model")
    parser.add_argument("image_path", help="Path to image")
    parser.add_argument("--task", choices=["detect", "vqa", "caption"], default="detect",
                       help="Task to perform")
    parser.add_argument("--question", help="Question for VQA task")
    parser.add_argument("--output", help="Output path for visualization")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Load model
    model, processor = load_model(args.model_path, args.device)
    
    # Run inference based on task
    if args.task == "detect":
        print("\n=== Component Detection ===")
        detections = detect_components(model, processor, args.image_path, args.device)
        
        print(f"\nDetected {len(detections)} components:")
        for i, det in enumerate(detections, 1):
            print(f"{i}. {det['label']}: {det['bbox']}")
        
        # Visualize if requested
        if args.output or len(detections) > 0:
            visualize_detections(args.image_path, detections, args.output)
    
    elif args.task == "vqa":
        if not args.question:
            print("Error: --question required for VQA task")
            return
        
        print(f"\n=== Visual Question Answering ===")
        print(f"Question: {args.question}")
        answer = answer_question(model, processor, args.image_path, args.question, args.device)
        print(f"Answer: {answer}")
    
    elif args.task == "caption":
        print("\n=== Image Captioning ===")
        caption = generate_caption(model, processor, args.image_path, args.device)
        print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
