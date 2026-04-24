# Troubleshooting Guide

Common issues and solutions for fine-tuning LFM2.5-VL-450M on ElectroCom61.

## Setup Issues

### Modal Authentication Fails

**Problem:** `modal setup` fails or authentication doesn't work.

**Solution:**
```bash
# Clear existing tokens
rm -rf ~/.modal

# Create new token
modal token new

# Verify it works
modal token list
```

### Hugging Face Login Issues

**Problem:** Can't access LiquidAI models.

**Solution:**
1. Make sure you have a Hugging Face account
2. Accept the model license at https://huggingface.co/LiquidAI/LFM2.5-VL-450M
3. Create an access token at https://huggingface.co/settings/tokens
4. Login with the token:
```bash
huggingface-cli login
```

### uv Installation Fails

**Problem:** `uv` command not found after installation.

**Solution:**
```bash
# Add to PATH
export PATH="$HOME/.cargo/bin:$PATH"

# Add to shell profile for persistence
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc  # or ~/.zshrc
source ~/.bashrc  # or ~/.zshrc
```

## Data Preparation Issues

### YOLO Labels Not Found

**Problem:** `Warning: ElectroCom61/train/labels does not exist`

**Solution:**
Make sure you're running from the project root directory where `ElectroCom61/` folder exists:
```bash
ls ElectroCom61/
# Should show: data.yaml, train/, test/, valid/, README files
```

### Empty JSONL Files

**Problem:** Generated JSONL files are empty or have very few samples.

**Solution:**
1. Check that label files exist and are not empty:
```bash
head ElectroCom61/train/labels/*.txt
```

2. Verify the class IDs in labels are valid (0-60):
```bash
awk '{print $1}' ElectroCom61/train/labels/*.txt | sort -u
```

3. Run with verbose output:
```bash
python prepare_electrocom.py --task all --limit 10
```

### Modal Volume Upload Fails

**Problem:** Data preparation on Modal fails to write to volume.

**Solution:**
1. Check volume exists:
```bash
modal volume list
```

2. Create volume manually if needed:
```bash
modal volume create electrocom-vlm
```

3. Try with smaller dataset first:
```bash
uv run python prepare_electrocom.py --task grounding --limit 100 --modal
```

## Training Issues

### Out of Memory (OOM)

**Problem:** Training crashes with CUDA out of memory error.

**Solution:**
1. Reduce batch size in config:
```yaml
per_device_train_batch_size: 2  # Reduce from 4
gradient_accumulation_steps: 8  # Increase to maintain effective batch size
```

2. Reduce LoRA rank:
```yaml
lora_r: 16  # Reduce from 32
lora_alpha: 32  # Reduce from 64
```

3. Use smaller image size:
```yaml
image_size: 512  # Reduce from 640
```

### Training Hangs or Freezes

**Problem:** Training starts but makes no progress.

**Solution:**
1. Check Modal logs:
```bash
modal app logs
```

2. Reduce number of workers:
```yaml
preprocessing_num_workers: 2  # Reduce from 4
```

3. Check data files are accessible:
```bash
modal volume ls electrocom-vlm
```

### Poor Training Metrics

**Problem:** Loss doesn't decrease or metrics are very low.

**Solution:**
1. Check learning rate - might be too high or too low:
```yaml
learning_rate: 1.0e-4  # Try lower
# or
learning_rate: 5.0e-4  # Try higher
```

2. Train for more epochs:
```yaml
num_train_epochs: 5  # Increase from 3
```

3. Verify data format is correct:
```bash
head -1 data/electrocom_grounding_train.jsonl | python -m json.tool
```

4. Check that bounding boxes are normalized (0-1):
```python
import json
with open('data/electrocom_grounding_train.jsonl') as f:
    sample = json.loads(f.readline())
    print(sample)
    # bbox values should be between 0 and 1
```

### Checkpoint Not Saved

**Problem:** Training completes but no checkpoint found.

**Solution:**
1. Check output directory in config:
```yaml
output_dir: "/electrocom-vlm/outputs"  # For Modal
# or
output_dir: "./outputs"  # For local
```

2. List Modal volume contents:
```bash
modal volume ls electrocom-vlm outputs/
```

3. Check disk space (local training):
```bash
df -h
```

## Testing Issues

### llama.cpp Not Found

**Problem:** `llama.cpp/llama-cli` command not found.

**Solution:**
1. Clone and build llama.cpp:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
cd ..
```

2. For macOS with Metal:
```bash
cd llama.cpp
make clean
LLAMA_METAL=1 make
cd ..
```

3. For CUDA:
```bash
cd llama.cpp
make clean
LLAMA_CUDA=1 make
cd ..
```

### GGUF Conversion Fails

**Problem:** `convert_hf_to_gguf.py` fails or produces errors.

**Solution:**
1. Update llama.cpp:
```bash
cd llama.cpp
git pull
make clean && make
cd ..
```

2. Install required Python packages:
```bash
pip install torch transformers sentencepiece protobuf
```

3. Check model files are complete:
```bash
ls -lh outputs/<run-name>/
# Should see: config.json, model.safetensors, etc.
```

### Model Outputs Gibberish

**Problem:** Model generates nonsensical or empty outputs.

**Solution:**
1. Check if model was actually fine-tuned:
```bash
# Compare file sizes
ls -lh outputs/<run-name>/adapter_model.safetensors
# Should be several MB
```

2. Verify you're using the right model path:
```bash
# Should point to the fine-tuned checkpoint, not base model
python test_model.py test ./outputs/<run-name>/model.gguf <image>
```

3. Try different generation parameters:
```bash
# Lower temperature for more deterministic output
./llama.cpp/llama-cli -m model.gguf --image test.jpg -p "prompt" --temp 0.1

# Increase max tokens
./llama.cpp/llama-cli -m model.gguf --image test.jpg -p "prompt" -n 1024
```

### Bounding Boxes Are Wrong

**Problem:** Model detects components but bounding boxes are incorrect.

**Solution:**
1. Verify training data has correct normalized coordinates:
```python
import json
with open('data/electrocom_grounding_train.jsonl') as f:
    for line in f:
        sample = json.loads(line)
        # Check bbox values are 0-1
        print(sample['conversations'][1]['value'])
        break
```

2. Check image size matches training:
```yaml
image_size: 640  # Should match YOLO training
```

3. Train longer on grounding task:
```yaml
train_datasets:
  - path: "/electrocom-vlm/electrocom_grounding_train.jsonl"
    weight: 2.0  # Increase weight
```

## Performance Issues

### Inference Too Slow

**Problem:** Model takes too long to generate predictions.

**Solution:**
1. Quantize the model:
```bash
python test_model.py quantize model.gguf --type Q4_K_M
```

2. Use smaller image size:
```bash
# Resize images before inference
convert input.jpg -resize 640x640 resized.jpg
```

3. Use GPU acceleration:
```bash
# For CUDA
./llama.cpp/llama-cli -m model.gguf --image test.jpg -ngl 99

# For Metal (macOS)
./llama.cpp/llama-cli -m model.gguf --image test.jpg -ngl 1
```

### High Memory Usage

**Problem:** Inference uses too much RAM/VRAM.

**Solution:**
1. Use more aggressive quantization:
```bash
python test_model.py quantize model.gguf --type Q4_0  # Smaller than Q4_K_M
```

2. Process images in smaller batches

3. Reduce context size:
```bash
./llama.cpp/llama-cli -m model.gguf --image test.jpg -c 2048
```

## General Tips

### Enable Debug Logging

Add to your Python scripts:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Check Modal Status

```bash
# View running apps
modal app list

# View logs
modal app logs <app-id>

# Stop running app
modal app stop <app-id>
```

### Verify Dataset Statistics

```python
import json
from collections import Counter

# Count samples per class
labels = []
with open('data/electrocom_grounding_train.jsonl') as f:
    for line in f:
        sample = json.loads(line)
        response = json.loads(sample['conversations'][1]['value'])
        labels.extend([det['label'] for det in response])

print(Counter(labels).most_common(10))
```

### Test with Simple Example First

Before running full training:
1. Prepare data with `--limit 100`
2. Train for 1 epoch
3. Test on a single image
4. If it works, scale up

## Still Having Issues?

1. Check the [Liquid AI Documentation](https://docs.liquid.ai/)
2. Search [leap-finetune issues](https://github.com/Liquid4All/leap-finetune/issues)
3. Ask on [Liquid AI Discord](https://discord.gg/liquidai)
4. Review [Modal documentation](https://modal.com/docs)

## Reporting Bugs

When reporting issues, include:
- Python version: `python --version`
- Package versions: `pip list | grep -E "modal|transformers|torch"`
- Config file used
- Full error message and traceback
- Steps to reproduce
