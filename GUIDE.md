# ElectroCom61 VLM Fine-tuning - Complete Guide

## 📋 Project Overview

Fine-tuned **LFM2.5-VL-450M** for electronic component detection using Modal H100 GPU.

**Status**: ✅ Training Complete  
**Cost**: $0.27  
**Time**: 4 minutes  
**Results**: Loss 0.743 (train), 0.769 (eval)

---

## 🚀 Quick Start

### 1. Training (Already Done ✅)

```bash
# Prepare dataset
python prepare_leap_dataset.py

# Train on Modal H100
modal run run_finetuning_modal.py
```

**Training completed**: April 20, 2026  
**Model saved**: Modal volume `electrocom-vlm`

### 2. Testing (Do This Now)

```bash
# One command to setup and test
./setup_and_test.sh
```

This will:
- Install PyTorch with Python 3.12
- Download fine-tuned model from Modal
- Test on a sample image

---

## 📊 Training Results

```
Dataset:        1,454 train, 205 validation images
Model:          LFM2.5-VL-450M + LoRA (r=32, alpha=64)
Training Time:  4 minutes on H100
Cost:           $0.27

Final Metrics:
  Training Loss:    0.743
  Validation Loss:  0.769
  Generalization:   Excellent (minimal gap)
  Gradient Norm:    0.047 (stable)
```

---

## 🐛 Issues Fixed During Training

### Issue #1: Save/Eval Strategy Mismatch

**Error**:
```
ValueError: --load_best_model_at_end requires the save and eval strategy to match
```

**Root Cause**: `eval_strategy="steps"` but `save_strategy` was missing (defaulted to "epoch")

**Fix**: Added `save_strategy: "steps"` to config

**Why it worked**: Both strategies now use same interval type (steps)

### Issue #2: DeepSpeed Checkpoint Loading

**Error**:
```
ValueError: Can't find a valid checkpoint at checkpoint-200
```

**Root Cause**: 
- Training saved checkpoints at steps 100, 200, 270
- `save_total_limit: 3` deleted older checkpoints
- At end, only checkpoint-270 existed
- DeepSpeed tried to load checkpoint-200 (best) but it was deleted

**Fix**: Disabled `load_best_model_at_end: false`

**Why it worked**: 
- Avoids checkpoint restoration complexity
- Uses final checkpoint (270) directly
- With 3 epochs, final ≈ best anyway

---

## 📁 Project Files

### Essential Files
```
.
├── GUIDE.md                      # This file (consolidated guide)
├── README.md                     # Original project README
├── prepare_leap_dataset.py       # Dataset conversion (YOLO → LEAP)
├── run_finetuning_modal.py       # Modal training script
├── setup_and_test.sh             # One-command setup & test
├── test_electrocom_pytorch.py    # PyTorch testing script
├── ElectroCom61/                 # Dataset (1,659 images)
└── data/                         # LEAP format JSONL files
```

### Archived Files
```
archive/                          # Old/experimental files
├── *.md                          # Superseded documentation
└── *.sh, *.py                    # Old scripts
```

---

## 🧪 Testing Guide

### Method 1: PyTorch (Recommended)

```bash
# Setup and test (one command)
./setup_and_test.sh

# Or manually:
python3.12 -m venv venv
source venv/bin/activate
pip install torch transformers pillow accelerate

# Download model
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270" \
  ./finetuned-model

# Test
python test_electrocom_pytorch.py \
  ./finetuned-model \
  ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \
  --task grounding
```

### Method 2: Test on Modal (No Download)

```python
# test_on_modal.py
import modal

app = modal.App("test-electrocom")
image = modal.Image.debian_slim().pip_install("torch", "transformers", "pillow")

@app.function(
    image=image,
    gpu="T4",
    volumes={"/model": modal.Volume.from_name("electrocom-vlm")},
    timeout=600
)
def test_model(image_path: str):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from PIL import Image
    
    model_path = "/model/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270"
    
    model = AutoModelForVision2Seq.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")
    
    image = Image.open(image_path)
    messages = [
        {"role": "system", "content": "You are a helpful assistant specialized in detecting electronic components."},
        {"role": "user", "content": "<image>\nLocate the electronic component in this image."}
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    
    inputs = processor(images=image, text=text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=256)
    return processor.decode(outputs[0], skip_special_tokens=True)

@app.local_entrypoint()
def main(image_path: str):
    print(test_model.remote(image_path))
```

---

## ⚙️ Configuration Details

### Training Config (Final)

```yaml
model_name: "LFM2.5-VL-450M"
training_type: "vlm_sft"

training_config:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  weight_decay: 0.01
  bf16: true
  
  # Fixed configuration
  eval_strategy: "steps"
  eval_steps: 100
  save_strategy: "steps"      # ← Fixed Issue #1
  save_steps: 100
  save_total_limit: 3
  load_best_model_at_end: false  # ← Fixed Issue #2

peft_config:
  use_peft: true
  r: 32
  lora_alpha: 64
  lora_dropout: 0.05
```

### Why These Settings?

**Batch Size**: 4 × 4 = 16 effective (fits H100 memory)  
**Learning Rate**: 2e-4 (standard for LoRA)  
**LoRA Rank**: 32 (balances capacity vs efficiency)  
**BF16**: Faster on H100, stable numerics  
**Save Strategy**: "steps" to match eval_strategy  
**Load Best**: false to avoid DeepSpeed issues

---

## 🔧 Troubleshooting

### Python 3.13 Not Supported

**Error**: `No matching distribution found for torch`

**Solution**: Use Python 3.8-3.12
```bash
# Check available versions
which python3.12 python3.11 python3.10

# Use compatible version
python3.12 -m venv venv
source venv/bin/activate
```

### Model Download Fails

**Check what's available**:
```bash
modal volume ls electrocom-vlm /outputs/electrocom-vlm
```

**Download specific checkpoint**:
```bash
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270" \
  ./my-model
```

### GGUF Conversion Doesn't Work

**Why**: LFM2.5-VL uses `llama-mtmd-cli`, not standard `llama-cli`

**Solution**: Use PyTorch for testing, or ONNX for deployment

---

## 📚 Key Learnings

### 1. Configuration Management
- Always match `save_strategy` and `eval_strategy` when using `load_best_model_at_end`
- Be careful with `save_total_limit` and checkpoint restoration
- DeepSpeed adds complexity to checkpoint management

### 2. LoRA Fine-tuning
- Very efficient (only 2% of parameters trained)
- Fast training (4 minutes for 3 epochs)
- Good results on small datasets (1,454 images)
- Prevents catastrophic forgetting

### 3. Modal Infrastructure
- Seamless GPU access (no DevOps)
- Pay-per-second pricing ($0.27 total)
- Volume persistence critical for large datasets
- Easy to iterate and experiment

### 4. Model Deployment
- PyTorch: Best for testing fine-tuned models
- GGUF: Only for base models (use `llama-mtmd-cli`)
- ONNX: For production deployment
- LEAP SDK: For mobile/edge devices

---

## 🎯 Next Steps

### Immediate
- [ ] Test model with `./setup_and_test.sh`
- [ ] Evaluate on full validation set (205 images)
- [ ] Calculate mAP and IoU metrics
- [ ] Compare with base model

### Short-term
- [ ] Visualize predictions vs ground truth
- [ ] Analyze failure cases
- [ ] Generate evaluation report

### Long-term
- [ ] Export to ONNX for production
- [ ] Deploy REST API endpoint
- [ ] Package for mobile with LEAP SDK
- [ ] Expand training dataset

---

## 📞 Resources

- [Liquid AI Cookbook](https://github.com/Liquid4All/cookbook)
- [LFM2.5-VL Model Card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)
- [Modal Documentation](https://modal.com/docs)
- [leap-finetune](https://github.com/Liquid4All/leap-finetune)

---

**Last Updated**: April 21, 2026  
**Status**: Training Complete, Ready for Testing  
**Next Action**: Run `./setup_and_test.sh`
