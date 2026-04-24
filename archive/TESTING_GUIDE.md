# Testing the Fine-tuned ElectroCom61 Model

## Overview

This guide shows how to test your fine-tuned LFM2.5-VL-450M model locally using llama.cpp CLI.

## ⚠️ IMPORTANT: LFM2.5-VL and llama.cpp

**UPDATE**: LFM2.5-VL models require `llama-mtmd-cli` (multimodal CLI), not the standard `llama-cli` + mmproj approach.

### Official GGUF Models

Liquid AI provides pre-converted GGUF models:
- **Repository**: https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF
- **Usage**: `llama-mtmd-cli -hf LiquidAI/LFM2.5-VL-450M-GGUF:Q4_0`

### For Fine-tuned Models

You have three options:

**Option 1: Use PyTorch Model Directly (Recommended)**
```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image

model = AutoModelForVision2Seq.from_pretrained("./electrocom-vlm-outputs/...")
processor = AutoProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")

image = Image.open("component.jpg")
inputs = processor(images=image, text="Locate the component", return_tensors="pt")
outputs = model.generate(**inputs)
```

**Option 2: Convert to ONNX**
```bash
# Export to ONNX for cross-platform deployment
python -m transformers.onnx --model=./electrocom-vlm-outputs/... onnx/
```

**Option 3: Experimental GGUF Conversion**
The standard llama.cpp conversion may not fully support LFM2.5-VL's architecture. If you want to try:

```bash
# Convert (may not work correctly)
python3 /usr/local/Cellar/llama.cpp/8680/bin/convert_hf_to_gguf.py \
  ./electrocom-vlm-outputs/... \
  --outfile electrocom-vlm-f16.gguf \
  --outtype f16

# Test with llama-mtmd-cli (if available)
llama-mtmd-cli -m electrocom-vlm-f16.gguf --image component.jpg
```

## Prerequisites (Updated)

- llama.cpp installed at `/usr/local/Cellar/llama.cpp/8680/`
- Hugging Face CLI (`hf` command)
- Test directory: `/Users/macbookpro/Documents/Coding/test-ai-model`

## Step-by-Step Process

### Step 1: Download the Fine-tuned Model from Modal

```bash
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude

# Download the entire outputs directory
modal volume get electrocom-vlm /data/outputs ./electrocom-vlm-outputs

# The merged model will be at:
# ./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347/
```

### Step 2: Convert to GGUF Format

The model needs to be converted from Hugging Face format to GGUF for llama.cpp.

```bash
cd /Users/macbookpro/Documents/Coding/test-ai-model

# Set the path to your downloaded model
MODEL_PATH="/Users/macbookpro/Documents/Coding/electronics-ai/claude/electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347"

# Convert to F16 GGUF
python3 /usr/local/Cellar/llama.cpp/8680/bin/convert_hf_to_gguf.py \
  "$MODEL_PATH" \
  --outfile electrocom-vlm-f16.gguf \
  --outtype f16
```

### Step 3: Quantize to Q4_K_M (Optional but Recommended)

Quantization reduces model size and increases inference speed with minimal quality loss.

```bash
# Quantize to Q4_K_M (4-bit quantization)
/usr/local/Cellar/llama.cpp/8680/bin/llama-quantize \
  electrocom-vlm-f16.gguf \
  electrocom-vlm-q4_k_m.gguf \
  Q4_K_M
```

**File sizes**:
- F16: ~900 MB
- Q4_K_M: ~250 MB (recommended for testing)

### Step 4: Extract Vision Projector (mmproj)

The vision projector connects the image encoder to the language model.

**Option A: Extract from your fine-tuned model**

```bash
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude

# Create extraction script
cat > extract_mmproj_electrocom.sh << 'EOF'
#!/bin/bash

MODEL_DIR="./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347"
OUTPUT_DIR="/Users/macbookpro/Documents/Coding/test-ai-model"

python3 /usr/local/Cellar/llama.cpp/8680/bin/convert_hf_to_gguf.py \
  "$MODEL_DIR" \
  --outfile "$OUTPUT_DIR/electrocom_vision.mmproj" \
  --outtype f16 \
  --projector-only

echo "✓ Vision projector extracted to $OUTPUT_DIR/electrocom_vision.mmproj"
EOF

chmod +x extract_mmproj_electrocom.sh
./extract_mmproj_electrocom.sh
```

**Option B: Use base model's mmproj (if extraction fails)**

The vision tower is usually not modified during LoRA fine-tuning, so you can use the base model's projector:

```bash
cd /Users/macbookpro/Documents/Coding/test-ai-model

# Download base model's mmproj
llama-cli \
  -hf LiquidAI/LFM2.5-VL-450M-GGUF \
  --mmproj-only \
  --mmproj-out electrocom_vision.mmproj
```

### Step 5: Test the Model

#### Basic Test Script

```bash
cd /Users/macbookpro/Documents/Coding/test-ai-model

# Create test script
cat > test_electrocom.sh << 'EOF'
#!/bin/bash

# Usage: ./test_electrocom.sh <image_path> [task_type]
# task_type: grounding (default), caption, vqa

IMAGE_PATH="$1"
TASK="${2:-grounding}"

if [ -z "$IMAGE_PATH" ]; then
    echo "Usage: $0 <image_path> [task_type]"
    echo "Example: $0 component.jpg grounding"
    exit 1
fi

if [ ! -f "$IMAGE_PATH" ]; then
    echo "Error: Image not found: $IMAGE_PATH"
    exit 1
fi

# Set prompts based on task
case "$TASK" in
    grounding)
        PROMPT="<|im_start|>system\nYou are a helpful assistant specialized in detecting electronic components.<|im_end|>\n<|im_start|>user\n<image>\nLocate the electronic component in this image. Provide the bounding box coordinates.<|im_end|>\n<|im_start|>assistant\n"
        ;;
    caption)
        PROMPT="<|im_start|>system\nYou are a helpful assistant specialized in describing electronic components.<|im_end|>\n<|im_start|>user\n<image>\nDescribe the electronic component in this image.<|im_end|>\n<|im_start|>assistant\n"
        ;;
    vqa)
        PROMPT="<|im_start|>system\nYou are a helpful assistant specialized in electronic components.<|im_end|>\n<|im_start|>user\n<image>\nWhat electronic component is shown in this image? Identify it and describe its characteristics.<|im_end|>\n<|im_start|>assistant\n"
        ;;
    *)
        echo "Unknown task: $TASK"
        echo "Available tasks: grounding, caption, vqa"
        exit 1
        ;;
esac

echo "Testing ElectroCom61 Fine-tuned Model"
echo "====================================="
echo "Image: $IMAGE_PATH"
echo "Task: $TASK"
echo ""

llama-cli \
  -m electrocom-vlm-q4_k_m.gguf \
  --mmproj electrocom_vision.mmproj \
  --image "$IMAGE_PATH" \
  -c 2048 \
  -p "$PROMPT" \
  -n 256 \
  --temp 0.1 \
  --min-p 0.15 \
  --repeat-penalty 1.05 \
  --image-max-tokens 256

echo ""
echo "====================================="
EOF

chmod +x test_electrocom.sh
```

#### Run Tests

```bash
# Test 1: Grounding task (bounding box detection)
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding

# Test 2: Caption task
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg caption

# Test 3: VQA task
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg vqa
```

### Step 6: Batch Testing

Test multiple images to evaluate model performance:

```bash
cat > batch_test_electrocom.sh << 'EOF'
#!/bin/bash

# Test on multiple images from test set
TEST_DIR="../electronics-ai/claude/ElectroCom61/test/images"
OUTPUT_DIR="./test_results"

mkdir -p "$OUTPUT_DIR"

# Get first 10 test images
IMAGES=($(ls "$TEST_DIR"/*.jpg | head -10))

echo "Testing ElectroCom61 model on ${#IMAGES[@]} images..."
echo ""

for img in "${IMAGES[@]}"; do
    basename=$(basename "$img")
    echo "Testing: $basename"
    
    ./test_electrocom.sh "$img" grounding > "$OUTPUT_DIR/${basename%.jpg}_result.txt" 2>&1
    
    echo "✓ Results saved to $OUTPUT_DIR/${basename%.jpg}_result.txt"
    echo ""
done

echo "Batch testing complete!"
echo "Results saved in: $OUTPUT_DIR/"
EOF

chmod +x batch_test_electrocom.sh
./batch_test_electrocom.sh
```

## Expected Output Format

### Grounding Task
```
The component is located at <box>[[x1,y1,x2,y2]]</box>
```

Where coordinates are in pixels relative to the image dimensions.

### Caption Task
```
This image shows a [component_type] with [characteristics].
```

### VQA Task
```
The electronic component is a [component_name]. It appears to be [description].
```

## Chat Template for LFM2.5-VL

The model uses the ChatML format:

```
<|im_start|>system
You are a helpful assistant specialized in detecting electronic components.
<|im_end|>
<|im_start|>user
<image>
[Your question here]
<|im_end|>
<|im_start|>assistant
```

## Troubleshooting

### Issue 1: Model Conversion Fails

**Error**: `KeyError: 'model.vision_tower'`

**Solution**: The merged model might not include vision tower weights. Use the checkpoint instead:

```bash
# Use checkpoint-270 instead of merged model
MODEL_PATH="./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270"

python3 /usr/local/Cellar/llama.cpp/8680/bin/convert_hf_to_gguf.py \
  "$MODEL_PATH" \
  --outfile electrocom-vlm-f16.gguf \
  --outtype f16
```

### Issue 2: mmproj Extraction Fails

**Solution**: Use the base model's vision projector:

```bash
# Download from Hugging Face
cd /Users/macbookpro/Documents/Coding/test-ai-model

# Option 1: Download pre-converted mmproj
wget https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main/mmproj-model-f16.gguf -O electrocom_vision.mmproj

# Option 2: Extract from base model
python3 /usr/local/Cellar/llama.cpp/8680/bin/convert_hf_to_gguf.py \
  LiquidAI/LFM2.5-VL-450M \
  --outfile electrocom_vision.mmproj \
  --outtype f16 \
  --projector-only
```

### Issue 3: Poor Results

**Possible causes**:
1. Wrong chat template
2. Temperature too high
3. Wrong mmproj file

**Solutions**:
```bash
# Try lower temperature
--temp 0.05

# Try different prompt format
-p "Locate the component: <image>"

# Verify mmproj matches model architecture
```

### Issue 4: Out of Memory

**Solution**: Use quantized model (Q4_K_M) instead of F16:

```bash
llama-cli \
  -m electrocom-vlm-q4_k_m.gguf \
  --mmproj electrocom_vision.mmproj \
  --image "$IMAGE" \
  -c 1024 \  # Reduce context size
  -n 128 \   # Reduce max tokens
  ...
```

## Performance Comparison

Test the same image with both base and fine-tuned models:

```bash
# Base model
llama-cli \
  -hf LiquidAI/LFM2.5-VL-450M-GGUF:Q4_K_M \
  --image component.jpg \
  -p "Locate the electronic component" \
  -n 128

# Fine-tuned model
./test_electrocom.sh component.jpg grounding
```

Compare:
- Accuracy of bounding boxes
- Component identification
- Response quality

## Upload to Hugging Face (Optional)

Share your fine-tuned model:

```bash
# Login to Hugging Face
hf auth login

# Upload GGUF model
hf upload erikku-sama/electrocom-vlm-q4-gguf \
  ./electrocom-vlm-q4_k_m.gguf \
  electrocom-vlm-q4_k_m.gguf

# Upload mmproj
hf upload erikku-sama/electrocom-vlm-q4-gguf \
  ./electrocom_vision.mmproj \
  mmproj-model-f16.gguf

# Upload README
cat > MODEL_CARD.md << 'EOF'
# ElectroCom61 Fine-tuned VLM

Fine-tuned LFM2.5-VL-450M for electronic component detection and grounding.

## Model Details
- Base: LiquidAI/LFM2.5-VL-450M
- Training: LoRA (r=32, alpha=64)
- Dataset: ElectroCom61 (1,454 training images)
- Task: Visual grounding of electronic components

## Usage
```bash
llama-cli \
  -m electrocom-vlm-q4_k_m.gguf \
  --mmproj mmproj-model-f16.gguf \
  --image component.jpg \
  -p "<|im_start|>user\n<image>\nLocate the component<|im_end|>\n<|im_start|>assistant\n"
```
EOF

hf upload erikku-sama/electrocom-vlm-q4-gguf ./MODEL_CARD.md README.md
```

## Next Steps

1. **Evaluate metrics**: Calculate mAP, IoU for bounding boxes
2. **Visualize results**: Draw predicted boxes on images
3. **Compare with base model**: Measure improvement
4. **Deploy**: Create API endpoint or mobile app
5. **Iterate**: Fine-tune further if needed

## References

- [llama.cpp Documentation](https://github.com/ggerganov/llama.cpp)
- [LFM2.5-VL Model Card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)
- [GGUF Format Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
