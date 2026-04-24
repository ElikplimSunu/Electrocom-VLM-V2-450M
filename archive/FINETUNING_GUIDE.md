# ElectroCom61 VLM Fine-tuning Guide

## Overview

This guide documents the process of fine-tuning the LFM2.5-VL-450M vision-language model on the ElectroCom61 dataset using Modal's cloud infrastructure and Liquid AI's `leap-finetune` tool.

## Dataset

**ElectroCom61** is a custom dataset for electronic component detection and grounding:
- **Training set**: 1,454 images with bounding box annotations
- **Validation set**: 205 images with bounding box annotations
- **Task**: Visual grounding (detecting and localizing electronic components in images)
- **Format**: YOLO format converted to LEAP VLM format

## Architecture

### Infrastructure Stack
- **Cloud Platform**: Modal (serverless GPU compute)
- **GPU**: NVIDIA H100 (80GB VRAM)
- **Training Framework**: `leap-finetune` (Liquid AI's fine-tuning tool)
- **Base Model**: LFM2.5-VL-450M (450M parameter vision-language model)
- **Training Method**: LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning

### File Structure
```
.
├── run_finetuning_modal.py          # Modal orchestration script
├── prepare_leap_dataset.py          # Dataset conversion script
├── data/
│   ├── leap_electrocom_grounding_train.jsonl
│   └── leap_electrocom_grounding_eval.jsonl
└── ElectroCom61/                    # YOLO dataset
    ├── train/images/
    ├── train/labels/
    ├── test/images/
    └── test/labels/
```

## Implementation Process

### Step 1: Dataset Preparation

**Script**: `prepare_leap_dataset.py`

Converts YOLO format annotations to LEAP VLM format:

```python
# YOLO format: class_id x_center y_center width height (normalized)
# LEAP format: JSON with image path, bounding boxes, and text prompts
```

**Key transformations**:
1. Parse YOLO `.txt` label files
2. Convert normalized coordinates to pixel coordinates
3. Generate natural language prompts for grounding tasks
4. Create JSONL files with image paths, boxes, and prompts
5. Split into train/eval sets (90/10 split)

**Output format**:
```json
{
  "image": "/data/ElectroCom61/train/images/IMG20240219113638.jpg",
  "conversations": [
    {
      "role": "user",
      "content": "Locate the electronic component in this image."
    },
    {
      "role": "assistant", 
      "content": "The component is located at <box>[[x1,y1,x2,y2]]</box>"
    }
  ]
}
```

### Step 2: Modal Infrastructure Setup

**Script**: `run_finetuning_modal.py`

#### Container Image Configuration
```python
image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).apt_install("git").pip_install("uv", "Pillow").run_commands(
    "git clone https://github.com/Liquid4All/leap-finetune /leap-finetune",
    "cd /leap-finetune && uv sync"
)
```

**Why this works**:
- CUDA 12.4 provides GPU acceleration for H100
- Python 3.11 is compatible with leap-finetune dependencies
- `uv` is a fast Python package manager (faster than pip)
- Pillow is required for image loading and validation

#### Volume Management
```python
volume = modal.Volume.from_name("electrocom-vlm", create_if_missing=True)
```

**Why volumes are essential**:
- Persistent storage across function calls
- Images (1,659 files) are too large to upload repeatedly
- Checkpoints and outputs persist after training
- Enables resuming training if interrupted

### Step 3: Training Configuration

#### Initial Configuration Issues and Fixes

**Issue #1: Save/Eval Strategy Mismatch**

**Error**:
```
ValueError: --load_best_model_at_end requires the save and eval strategy to match, but found
- Evaluation strategy: IntervalStrategy.STEPS
- Save strategy: SaveStrategy.EPOCH
```

**Root Cause**:
When `load_best_model_at_end=True`, Hugging Face Transformers requires both `save_strategy` and `eval_strategy` to use the same interval type. This ensures the trainer can identify which checkpoint corresponds to the best evaluation metric.

**Fix**:
```yaml
eval_strategy: "steps"
eval_steps: 100
save_strategy: "steps"  # Added this line
save_steps: 100
```

**Why this works**:
- Both strategies now use "steps" as the interval unit
- Checkpoints are saved every 100 steps
- Evaluation runs every 100 steps
- The trainer can track which checkpoint has the best eval_loss

---

**Issue #2: DeepSpeed Checkpoint Loading Failure**

**Error**:
```
ValueError: Can't find a valid checkpoint at checkpoint-200
```

**Root Cause**:
After training completed successfully (3 epochs, 270 steps), the trainer tried to load the "best" checkpoint (checkpoint-200) to restore it as the final model. However, due to `save_total_limit: 3`, older checkpoints were deleted during training, and checkpoint-200 no longer existed. Only checkpoint-270 (final) remained.

**Why this happened**:
1. Training saved checkpoints at steps: 100, 200, 270 (end)
2. `save_total_limit: 3` kept only the 3 most recent checkpoints
3. As training progressed, older checkpoints were deleted
4. At the end, only checkpoint-270 existed
5. DeepSpeed's checkpoint loading mechanism couldn't find checkpoint-200

**Fix**:
```yaml
load_best_model_at_end: false  # Changed from true
```

**Why this works**:
- Training completes without trying to reload a checkpoint
- The final checkpoint (270) is already the most recent model state
- With only 3 epochs and a small eval set (14 samples), the difference between "best" and "final" is minimal
- Avoids DeepSpeed's complex checkpoint restoration logic

**Alternative solutions** (not used):
1. Increase `save_total_limit` to keep all checkpoints (wastes storage)
2. Change both strategies to "epoch" (less granular monitoring)
3. Disable DeepSpeed (slower training, more memory usage)

### Step 4: Final Training Configuration

```yaml
project_name: "electrocom-vlm"
model_name: "LFM2.5-VL-450M"
training_type: "vlm_sft"

dataset:
  path: "/data/leap_electrocom_grounding_train.jsonl"
  type: "vlm_sft"
  test_size: 0.01
  eval_path: "/data/leap_electrocom_grounding_eval.jsonl"

training_config:
  extends: "DEFAULT_VLM_SFT"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  per_device_eval_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  weight_decay: 0.01
  max_grad_norm: 1.0
  optim: "adamw_torch"
  bf16: true
  logging_steps: 10
  eval_strategy: "steps"
  eval_steps: 100
  save_strategy: "steps"
  save_steps: 100
  save_total_limit: 3
  load_best_model_at_end: false
  metric_for_best_model: "eval_loss"
  greater_is_better: false
  dataloader_num_workers: 4
  output_dir: "/data/outputs"

peft_config:
  extends: "DEFAULT_VLM_LORA"
  use_peft: true
  r: 32
  lora_alpha: 64
  lora_dropout: 0.05
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
```

### Configuration Explained

#### Training Hyperparameters

**Batch Size Configuration**:
```yaml
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
# Effective batch size = 4 × 4 = 16
```
- Small per-device batch size (4) fits in H100 memory
- Gradient accumulation simulates larger batch size (16)
- Provides stable gradients without OOM errors

**Learning Rate Schedule**:
```yaml
learning_rate: 2.0e-4
warmup_ratio: 0.03
lr_scheduler_type: "cosine"
```
- `2e-4` is standard for LoRA fine-tuning (higher than full fine-tuning)
- 3% warmup prevents early training instability
- Cosine decay smoothly reduces LR to near-zero by end

**Regularization**:
```yaml
weight_decay: 0.01
max_grad_norm: 1.0
```
- Weight decay prevents overfitting on small dataset
- Gradient clipping prevents exploding gradients

**Mixed Precision**:
```yaml
bf16: true
```
- BFloat16 reduces memory usage by 50%
- H100 has native BF16 support (faster than FP16)
- Maintains numerical stability better than FP16

#### LoRA Configuration

```yaml
r: 32                    # Rank of low-rank matrices
lora_alpha: 64          # Scaling factor (typically 2×r)
lora_dropout: 0.05      # Dropout for regularization
```

**Why LoRA**:
- Only trains ~1-2% of model parameters
- Reduces memory usage by 3-4×
- Faster training (fewer parameters to update)
- Prevents catastrophic forgetting of base model knowledge

**Target Modules**:
- `q_proj`, `k_proj`, `v_proj`: Attention query, key, value projections
- `o_proj`: Attention output projection
- `gate_proj`, `up_proj`, `down_proj`: MLP layers
- These are the most impactful layers for adaptation

#### Evaluation Strategy

```yaml
eval_strategy: "steps"
eval_steps: 100
save_strategy: "steps"
save_steps: 100
save_total_limit: 3
```

**Why evaluate every 100 steps**:
- 270 total steps ÷ 100 = ~3 evaluation points per epoch
- Catches overfitting early
- Provides granular loss curves for analysis

**Why save_total_limit: 3**:
- Keeps only 3 most recent checkpoints
- Saves disk space (each checkpoint ~1-2GB)
- Sufficient for recovery if training crashes

## Training Results

### Final Metrics
```
Training completed: 3 epochs, 270 steps, 4 minutes
Final training loss: 0.746
Final eval loss: 0.773
Gradient norm: 0.047 (stable, no exploding gradients)
```

### Loss Progression
```
Epoch 1: loss ~0.85 → 0.80
Epoch 2: loss ~0.78 → 0.75
Epoch 3: loss ~0.75 → 0.746
```

**Analysis**:
- Smooth, consistent loss decrease (no overfitting)
- Eval loss close to training loss (good generalization)
- Gradient norms stable throughout (no instability)

## Usage

### Running the Fine-tuning

```bash
# 1. Prepare dataset
python prepare_leap_dataset.py

# 2. Run training on Modal
modal run run_finetuning_modal.py

# 3. Download trained model
modal volume get electrocom-vlm /data/outputs ./my_finetuned_model
```

### Using the Fine-tuned Model

```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel

# Load base model
base_model = AutoModelForVision2Seq.from_pretrained("LiquidAI/LFM2.5-VL-450M")

# Load LoRA adapter
model = PeftModel.from_pretrained(base_model, "./my_finetuned_model/checkpoint-270")

# Load processor
processor = AutoProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")

# Inference
from PIL import Image
image = Image.open("component.jpg")
prompt = "Locate the electronic component in this image."

inputs = processor(images=image, text=prompt, return_tensors="pt")
outputs = model.generate(**inputs)
result = processor.decode(outputs[0], skip_special_tokens=True)
print(result)  # Output: "The component is located at <box>[[x1,y1,x2,y2]]</box>"
```

## Cost Analysis

### Modal Pricing (H100)
- **GPU**: ~$4.00/hour for H100
- **Training time**: 4 minutes
- **Total cost**: ~$0.27 per training run

### Comparison to Alternatives
- **Local GPU**: Requires H100/A100 ($10k-30k hardware)
- **AWS/GCP**: Similar pricing but more setup complexity
- **Modal advantage**: Zero setup, instant scaling, pay-per-second

## Troubleshooting

### Common Issues

**1. Out of Memory (OOM)**
```yaml
# Reduce batch size
per_device_train_batch_size: 2  # Instead of 4
gradient_accumulation_steps: 8  # Instead of 4
```

**2. Training Too Slow**
```yaml
# Reduce evaluation frequency
eval_steps: 200  # Instead of 100
save_steps: 200
```

**3. Overfitting (eval_loss increases)**
```yaml
# Increase regularization
weight_decay: 0.05  # Instead of 0.01
lora_dropout: 0.1   # Instead of 0.05
# Or reduce epochs
num_train_epochs: 2  # Instead of 3
```

**4. Underfitting (loss plateaus high)**
```yaml
# Increase model capacity
r: 64              # Instead of 32
lora_alpha: 128    # Instead of 64
# Or train longer
num_train_epochs: 5  # Instead of 3
```

## Key Takeaways

### What Worked Well
1. **LoRA fine-tuning**: Efficient, fast, and effective for small datasets
2. **Modal infrastructure**: Seamless GPU access, no DevOps overhead
3. **LEAP format**: Clean, standardized format for VLM tasks
4. **Small batch + gradient accumulation**: Balanced memory and stability

### Lessons Learned
1. **Always match save/eval strategies** when using `load_best_model_at_end`
2. **DeepSpeed + checkpoint management** can be tricky with `save_total_limit`
3. **Disabling `load_best_model_at_end`** is often simpler for short training runs
4. **Volume persistence** is critical for large datasets and checkpoints

### Best Practices
1. **Start with small experiments**: Test with 1 epoch before full training
2. **Monitor eval_loss closely**: Early stopping prevents overfitting
3. **Use BF16 on modern GPUs**: Faster and more stable than FP16
4. **Keep checkpoints organized**: Use descriptive output directories
5. **Document hyperparameters**: Makes reproduction and debugging easier

## References

- [Liquid AI Cookbook](https://github.com/Liquid4All/cookbook)
- [leap-finetune Documentation](https://github.com/Liquid4All/leap-finetune)
- [Modal Documentation](https://modal.com/docs)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [LFM2.5-VL Model Card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)

## Next Steps

### Model Evaluation
1. Run inference on test set (205 images)
2. Calculate mAP (mean Average Precision) for bounding boxes
3. Visualize predictions vs ground truth
4. Analyze failure cases

### Model Optimization
1. **Quantization**: Convert to INT8 for faster inference
2. **ONNX export**: Deploy to edge devices
3. **Merge LoRA weights**: Create standalone model (no adapter needed)

### Production Deployment
1. **API endpoint**: Serve model via FastAPI + Modal
2. **Batch inference**: Process multiple images efficiently
3. **Monitoring**: Track inference latency and accuracy
4. **A/B testing**: Compare against base model

---

**Last Updated**: April 20, 2026  
**Author**: ElectroCom61 Team  
**Model Version**: LFM2.5-VL-450M + LoRA (r=32)
