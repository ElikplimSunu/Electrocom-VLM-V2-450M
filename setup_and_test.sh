#!/bin/bash

set -e

echo "=========================================="
echo "ElectroCom61 Model Setup & Test"
echo "=========================================="
echo ""

# Check for compatible Python version
echo "Checking Python version..."
if command -v python3.12 &> /dev/null; then
    PYTHON=python3.12
    PIP=pip3.12
    echo "✓ Using Python 3.12"
elif command -v python3.11 &> /dev/null; then
    PYTHON=python3.11
    PIP=pip3.11
    echo "✓ Using Python 3.11"
elif command -v python3.10 &> /dev/null; then
    PYTHON=python3.10
    PIP=pip3.10
    echo "✓ Using Python 3.10"
else
    echo "❌ Error: Need Python 3.8-3.12 (PyTorch doesn't support 3.13 yet)"
    echo ""
    echo "Install Python 3.12:"
    echo "  brew install python@3.12"
    exit 1
fi

echo ""

# Create virtual environment with compatible Python
echo "Creating virtual environment..."
rm -rf venv
$PYTHON -m venv venv
source venv/bin/activate

echo "✓ Virtual environment created"
echo ""

# Step 1: Install PyTorch (standard, not nightly)
echo "Step 1: Installing PyTorch and dependencies..."
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install transformers pillow accelerate

echo "✓ Dependencies installed"
echo ""

# Step 2: Download the model (checkpoint-270)
echo "Step 2: Downloading fine-tuned model..."
echo "This will take a few minutes..."
echo ""

# Remove old download if exists
rm -rf ./finetuned-model

# Download checkpoint-270
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270" \
  ./finetuned-model-temp

# Move to correct location (Modal creates nested dirs)
if [ -d "./finetuned-model-temp/outputs" ]; then
    mv ./finetuned-model-temp/outputs/electrocom-vlm/*/checkpoint-270 ./finetuned-model
    rm -rf ./finetuned-model-temp
else
    mv ./finetuned-model-temp ./finetuned-model
fi

echo "✓ Model downloaded"
echo ""

# Step 3: Verify model files
echo "Step 3: Verifying model files..."
if [ -f "./finetuned-model/config.json" ]; then
    echo "✓ Found config.json"
else
    echo "❌ config.json not found!"
    echo "Model directory contents:"
    ls -la ./finetuned-model/
    exit 1
fi

echo ""

# Step 4: Test the model
echo "Step 4: Testing model..."
echo ""

# Find a test image
TEST_IMAGE=$(find ./ElectroCom61/test/images -name "*.jpg" | head -1)

if [ -z "$TEST_IMAGE" ]; then
    echo "❌ No test images found in ./ElectroCom61/test/images/"
    exit 1
fi

echo "Using test image: $(basename $TEST_IMAGE)"
echo ""

# Run the test
$PYTHON test_electrocom_pytorch.py \
  ./finetuned-model \
  "$TEST_IMAGE" \
  --task grounding

echo ""
echo "=========================================="
echo "✓ Setup and test complete!"
echo "=========================================="
echo ""
echo "Virtual environment is active. To test more images:"
echo "  python test_electrocom_pytorch.py ./finetuned-model <image_path> --task grounding"
echo ""
echo "To deactivate virtual environment:"
echo "  deactivate"
echo ""
