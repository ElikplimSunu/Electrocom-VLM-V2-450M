#!/bin/bash

# Download ElectroCom61 Fine-tuned Model from Modal
# Corrected version with proper paths

set -e

echo "========================================"
echo "Downloading ElectroCom61 Fine-tuned Model"
echo "========================================"
echo ""

# Get the latest training run (most recent timestamp)
echo "Finding latest training run..."
LATEST_RUN=$(modal volume ls electrocom-vlm /outputs/electrocom-vlm | grep "lora_a-" | tail -1 | awk '{print $1}')

if [ -z "$LATEST_RUN" ]; then
    echo "❌ Error: No training runs found in Modal volume"
    echo ""
    echo "Available directories:"
    modal volume ls electrocom-vlm /outputs/electrocom-vlm
    exit 1
fi

echo "✓ Found latest run: $(basename $LATEST_RUN)"
echo ""

# Download the model
echo "Downloading model..."
echo "This may take a few minutes..."
echo ""

modal volume get electrocom-vlm "$LATEST_RUN" ./electrocom-vlm-outputs

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✓ Download Complete!"
    echo "========================================"
    echo ""
    echo "Model saved to: ./electrocom-vlm-outputs/$(basename $LATEST_RUN)"
    echo ""
    
    # Check if merged model exists
    MERGED_MODEL=$(find ./electrocom-vlm-outputs -name "*lora_m-*" -type d 2>/dev/null | head -1)
    
    if [ -n "$MERGED_MODEL" ]; then
        echo "✓ Found merged model (ready to use):"
        echo "  $MERGED_MODEL"
    else
        echo "⚠️  Merged model not found, using checkpoint:"
        CHECKPOINT=$(find ./electrocom-vlm-outputs -name "checkpoint-*" -type d 2>/dev/null | tail -1)
        echo "  $CHECKPOINT"
    fi
    
    echo ""
    echo "Next steps:"
    echo "  1. Install dependencies: pip3 install torch transformers pillow"
    echo "  2. Test the model: python3 test_electrocom_pytorch.py <model_path> <image_path>"
    echo ""
else
    echo ""
    echo "❌ Download failed!"
    exit 1
fi
