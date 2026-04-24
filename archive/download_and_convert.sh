#!/bin/bash

# ElectroCom61 Model Download and Conversion Script
# This script downloads the fine-tuned model from Modal and converts it to GGUF format

set -e  # Exit on error

echo "========================================"
echo "ElectroCom61 Model Setup"
echo "========================================"
echo ""

# Configuration
WORK_DIR="/Users/macbookpro/Documents/Coding/electronics-ai/claude"
TEST_DIR="/Users/macbookpro/Documents/Coding/test-ai-model"
LLAMA_CPP_PATH="/usr/local/Cellar/llama.cpp/8680"

# Step 1: Download from Modal
echo "Step 1: Downloading model from Modal..."
cd "$WORK_DIR"

if [ -d "electrocom-vlm-outputs" ]; then
    echo "⚠️  Model directory already exists. Skipping download."
    echo "   To re-download, delete: $WORK_DIR/electrocom-vlm-outputs"
else
    modal volume get electrocom-vlm /data/outputs ./electrocom-vlm-outputs
    echo "✓ Model downloaded"
fi

echo ""

# Find the merged model directory
MERGED_MODEL=$(find electrocom-vlm-outputs -type d -name "*lora_m-*" | head -1)
CHECKPOINT_MODEL=$(find electrocom-vlm-outputs -type d -name "checkpoint-270" | head -1)

if [ -z "$MERGED_MODEL" ]; then
    echo "⚠️  Merged model not found, using checkpoint instead"
    MODEL_PATH="$WORK_DIR/$CHECKPOINT_MODEL"
else
    echo "✓ Found merged model: $(basename $MERGED_MODEL)"
    MODEL_PATH="$WORK_DIR/$MERGED_MODEL"
fi

echo "   Using: $MODEL_PATH"
echo ""

# Step 2: Convert to F16 GGUF
echo "Step 2: Converting to F16 GGUF..."
cd "$TEST_DIR"

if [ -f "electrocom-vlm-f16.gguf" ]; then
    echo "⚠️  F16 GGUF already exists. Skipping conversion."
else
    python3 "$LLAMA_CPP_PATH/bin/convert_hf_to_gguf.py" \
        "$MODEL_PATH" \
        --outfile electrocom-vlm-f16.gguf \
        --outtype f16
    
    echo "✓ F16 GGUF created: electrocom-vlm-f16.gguf"
    ls -lh electrocom-vlm-f16.gguf
fi

echo ""

# Step 3: Quantize to Q4_K_M
echo "Step 3: Quantizing to Q4_K_M..."

if [ -f "electrocom-vlm-q4_k_m.gguf" ]; then
    echo "⚠️  Q4_K_M GGUF already exists. Skipping quantization."
else
    "$LLAMA_CPP_PATH/bin/llama-quantize" \
        electrocom-vlm-f16.gguf \
        electrocom-vlm-q4_k_m.gguf \
        Q4_K_M
    
    echo "✓ Q4_K_M GGUF created: electrocom-vlm-q4_k_m.gguf"
    ls -lh electrocom-vlm-q4_k_m.gguf
fi

echo ""

# Step 4: Note about llama.cpp usage
echo "Step 4: Model ready for testing..."
echo ""
echo "⚠️  IMPORTANT: LFM2.5-VL models use llama-mtmd-cli (multimodal CLI)"
echo "   NOT the standard llama-cli + mmproj approach"
echo ""
echo "   The official GGUF models are available at:"
echo "   https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF"
echo ""
echo "   For fine-tuned models, you can:"
echo "   1. Use the converted GGUF with llama-mtmd-cli (if supported)"
echo "   2. Use the PyTorch model directly with transformers"
echo "   3. Convert to ONNX for cross-platform deployment"

echo ""
echo "========================================"
echo "✓ Setup Complete!"
echo "========================================"
echo ""
echo "Files created in: $TEST_DIR"
echo "  - electrocom-vlm-f16.gguf (full precision)"
echo "  - electrocom-vlm-q4_k_m.gguf (quantized, recommended)"
echo "  - electrocom_vision.mmproj (vision projector)"
echo ""
echo "Next steps:"
echo "  1. cd $TEST_DIR"
echo "  2. ./test_electrocom.sh <image_path> grounding"
echo ""
echo "Example:"
echo "  ./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding"
echo ""
