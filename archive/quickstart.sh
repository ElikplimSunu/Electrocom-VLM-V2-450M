#!/bin/bash
# Quick start script for ElectroCom61 VLM fine-tuning

set -e  # Exit on error

echo "🚀 ElectroCom61 VLM Fine-tuning Quick Start"
echo "==========================================="
echo ""

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Install dependencies
echo "📦 Installing dependencies..."
uv sync

# Check Modal setup
echo ""
echo "🔐 Checking Modal setup..."
if ! uv run python -c "import modal; modal.config._profile" &> /dev/null; then
    echo "⚠️  Modal not configured. Running setup..."
    uv run python -m modal setup
else
    echo "✓ Modal is configured"
fi

# Check Hugging Face login
echo ""
echo "🤗 Checking Hugging Face login..."
if ! uv run python -c "from huggingface_hub import HfFolder; assert HfFolder.get_token()" &> /dev/null; then
    echo "⚠️  Not logged in to Hugging Face. Running login..."
    uv run huggingface-cli login
else
    echo "✓ Logged in to Hugging Face"
fi

# Prepare data
echo ""
echo "📊 Preparing dataset..."
read -p "Run data preparation on Modal? (y/n, default: y): " use_modal
use_modal=${use_modal:-y}

if [[ $use_modal == "y" ]]; then
    echo "Running data preparation on Modal..."
    uv run python prepare_electrocom.py --task all --modal
else
    echo "Running data preparation locally (limited to 100 samples)..."
    uv run python prepare_electrocom.py --task all --limit 100
fi

# Clone leap-finetune if not exists
echo ""
if [ ! -d "leap-finetune" ]; then
    echo "📥 Cloning leap-finetune..."
    git clone https://github.com/Liquid4All/leap-finetune/
    cd leap-finetune
    uv sync
    cd ..
else
    echo "✓ leap-finetune already cloned"
fi

# Ask which config to use
echo ""
echo "🎯 Choose training configuration:"
echo "1. Multi-task (grounding + VQA + captioning) - Recommended"
echo "2. Grounding only (object detection)"
echo "3. Local training (requires local GPU)"
read -p "Enter choice (1-3, default: 1): " config_choice
config_choice=${config_choice:-1}

case $config_choice in
    1)
        config_file="configs/electrocom_multitask_modal.yaml"
        ;;
    2)
        config_file="configs/electrocom_grounding_only.yaml"
        ;;
    3)
        config_file="configs/electrocom_local.yaml"
        ;;
    *)
        echo "Invalid choice, using multi-task config"
        config_file="configs/electrocom_multitask_modal.yaml"
        ;;
esac

echo ""
echo "✅ Setup complete!"
echo ""
echo "To start fine-tuning, run:"
echo "  cd leap-finetune"
echo "  uv run leap-finetune ../$config_file"
echo ""
echo "After training completes, download your model:"
echo "  modal volume ls electrocom-vlm outputs/"
echo "  modal volume get electrocom-vlm /electrocom-vlm/outputs/<run-name> ./outputs"
echo ""
echo "Then test with llama.cpp:"
echo "  python test_model.py full ./outputs/<run-name> ElectroCom61/test/images/<image>.jpg"
echo ""
