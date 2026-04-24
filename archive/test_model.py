"""
Test the fine-tuned LFM2.5-VL-450M model with llama.cpp CLI.
This script helps you convert and test the model after fine-tuning.
"""
import subprocess
import sys
from pathlib import Path
import argparse


def convert_to_gguf(model_path: str, output_path: str = None):
    """
    Convert the fine-tuned model to GGUF format for llama.cpp.
    
    Args:
        model_path: Path to the fine-tuned model checkpoint
        output_path: Output path for GGUF file (optional)
    """
    if output_path is None:
        output_path = str(Path(model_path).parent / "model.gguf")
    
    print(f"Converting model from {model_path} to {output_path}")
    
    # Note: You'll need llama.cpp installed and the conversion script
    # Clone llama.cpp: git clone https://github.com/ggerganov/llama.cpp
    # Build it: cd llama.cpp && make
    
    try:
        cmd = [
            "python",
            "llama.cpp/convert_hf_to_gguf.py",
            model_path,
            "--outfile", output_path,
            "--outtype", "f16"
        ]
        
        subprocess.run(cmd, check=True)
        print(f"✓ Model converted successfully to {output_path}")
        return output_path
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Conversion failed: {e}")
        print("\nMake sure you have llama.cpp installed:")
        print("  git clone https://github.com/ggerganov/llama.cpp")
        print("  cd llama.cpp && make")
        sys.exit(1)
    except FileNotFoundError:
        print("✗ llama.cpp not found. Please install it first:")
        print("  git clone https://github.com/ggerganov/llama.cpp")
        print("  cd llama.cpp && make")
        sys.exit(1)


def test_with_llama_cpp(gguf_path: str, image_path: str, prompt: str = None):
    """
    Test the model using llama.cpp CLI.
    
    Args:
        gguf_path: Path to the GGUF model file
        image_path: Path to test image
        prompt: Optional custom prompt
    """
    if prompt is None:
        prompt = "Inspect the image and detect all electronic components. Provide result as a valid JSON: [{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1."
    
    print(f"\nTesting model with image: {image_path}")
    print(f"Prompt: {prompt}\n")
    
    try:
        # Run llama.cpp with vision model
        cmd = [
            "./llama.cpp/llama-cli",
            "-m", gguf_path,
            "--image", image_path,
            "-p", prompt,
            "-n", "512",  # Max tokens to generate
            "--temp", "0.1",  # Low temperature for more deterministic output
        ]
        
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("Model output:")
        print(result.stdout)
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Inference failed: {e}")
        print(e.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print("✗ llama.cpp CLI not found. Make sure it's built:")
        print("  cd llama.cpp && make")
        sys.exit(1)


def quantize_model(gguf_path: str, quantization: str = "Q4_K_M"):
    """
    Quantize the GGUF model for smaller size and faster inference.
    
    Args:
        gguf_path: Path to the GGUF model file
        quantization: Quantization type (Q4_K_M, Q5_K_M, Q8_0, etc.)
    """
    output_path = str(Path(gguf_path).with_suffix(f".{quantization}.gguf"))
    
    print(f"Quantizing model to {quantization} format...")
    
    try:
        cmd = [
            "./llama.cpp/llama-quantize",
            gguf_path,
            output_path,
            quantization
        ]
        
        subprocess.run(cmd, check=True)
        print(f"✓ Model quantized successfully to {output_path}")
        return output_path
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Quantization failed: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Test fine-tuned LFM2.5-VL-450M model with llama.cpp"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Convert command
    convert_parser = subparsers.add_parser("convert", help="Convert model to GGUF format")
    convert_parser.add_argument("model_path", help="Path to fine-tuned model checkpoint")
    convert_parser.add_argument("--output", help="Output GGUF file path")
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Test model with an image")
    test_parser.add_argument("gguf_path", help="Path to GGUF model file")
    test_parser.add_argument("image_path", help="Path to test image")
    test_parser.add_argument("--prompt", help="Custom prompt")
    
    # Quantize command
    quant_parser = subparsers.add_parser("quantize", help="Quantize GGUF model")
    quant_parser.add_argument("gguf_path", help="Path to GGUF model file")
    quant_parser.add_argument("--type", default="Q4_K_M", 
                             help="Quantization type (Q4_K_M, Q5_K_M, Q8_0)")
    
    # Full pipeline command
    full_parser = subparsers.add_parser("full", help="Run full pipeline: convert, quantize, test")
    full_parser.add_argument("model_path", help="Path to fine-tuned model checkpoint")
    full_parser.add_argument("image_path", help="Path to test image")
    full_parser.add_argument("--quantize", default="Q4_K_M", help="Quantization type")
    
    args = parser.parse_args()
    
    if args.command == "convert":
        convert_to_gguf(args.model_path, args.output)
        
    elif args.command == "test":
        test_with_llama_cpp(args.gguf_path, args.image_path, args.prompt)
        
    elif args.command == "quantize":
        quantize_model(args.gguf_path, args.type)
        
    elif args.command == "full":
        # Full pipeline
        print("=== Step 1: Converting to GGUF ===")
        gguf_path = convert_to_gguf(args.model_path)
        
        print("\n=== Step 2: Quantizing model ===")
        quant_path = quantize_model(gguf_path, args.quantize)
        
        print("\n=== Step 3: Testing model ===")
        test_with_llama_cpp(quant_path, args.image_path)
        
        print("\n✓ Full pipeline completed successfully!")
        print(f"Quantized model saved to: {quant_path}")
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
