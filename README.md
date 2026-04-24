# Fine-tune LFM2.5-VL-450M on ElectroCom61 Dataset

> **⚠️ IMPORTANT UPDATE (April 21, 2026)**: For testing the fine-tuned model, read [`TESTING_CORRECTED.md`](TESTING_CORRECTED.md) first!  
> The llama.cpp/GGUF conversion approach doesn't work correctly for LFM2.5-VL. Use PyTorch testing instead.

This project fine-tunes Liquid AI's **LFM2.5-VL-450M** vision-language model on the **ElectroCom61** dataset for electronic component detection and recognition. The fine-tuned model can:

- **Detect and localize** electronic components with bounding boxes (grounding)
- **Answer questions** about components in images (VQA)
- **Generate descriptions** of electronic components (captioning)

## 📋 Prerequisites

- Python 3.10+
- Modal account (for cloud training) - [Get $30 free credit](https://modal.com)
- Hugging Face account with access to LiquidAI models
- llama.cpp (for testing the fine-tuned model)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv sync
```

### 2. Setup Modal and Hugging Face

```bash
# Setup Modal (follow the prompts)
uv run python -m modal setup

# Login to Hugging Face
uv run huggingface-cli login
```

### 3. Prepare the Dataset

The ElectroCom61 dataset contains 2,071 images of 61 different electronic components in YOLO format. We'll convert it to the JSONL format required by leap-finetune.

**Option A: Run on Modal (Recommended)**
```bash
# Process all tasks (grounding, VQA, captioning) on Modal
uv run python prepare_electrocom.py --task all --modal
```

**Option B: Run Locally**
```bash
# Process locally (for testing with limited samples)
uv run python prepare_electrocom.py --task all --limit 100
```

This creates the following files:
- `electrocom_grounding_train.jsonl` - Object detection training data
- `electrocom_grounding_eval.jsonl` - Object detection evaluation data
- `electrocom_vqa_train.jsonl` - Visual Q&A training data
- `electrocom_vqa_eval.jsonl` - Visual Q&A evaluation data
- `electrocom_caption_train.jsonl` - Captioning training data
- `electrocom_caption_eval.jsonl` - Captioning evaluation data

### 4. Clone leap-finetune

```bash
# Clone the fine-tuning framework
git clone https://github.com/Liquid4All/leap-finetune/
cd leap-finetune
uv sync
cd ..
```

### 5. Start Fine-tuning

Choose a configuration based on your needs:

**Option A: Multi-task Training (Recommended)**
```bash
cd leap-finetune
uv run leap-finetune ../configs/electrocom_multitask_modal.yaml
```

**Option B: Grounding Only**
```bash
cd leap-finetune
uv run leap-finetune ../configs/electrocom_grounding_only.yaml
```

**Option C: Local Training (requires GPU)**
```bash
cd leap-finetune
uv run leap-finetune ../configs/electrocom_local.yaml
```

The training will:
- Run on an H100 GPU (Modal) or your local GPU
- Stream logs to your terminal
- Save checkpoints to Modal volume or local `./outputs/` directory
- Take approximately 1-2 hours depending on configuration

### 6. Download the Fine-tuned Model

```bash
# List available checkpoints
modal volume ls electrocom-vlm outputs/

# Download the best checkpoint
modal volume get electrocom-vlm /electrocom-vlm/outputs/<run-name> ./outputs
```

### 7. Test with llama.cpp

First, install llama.cpp:

```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
cd ..
```

Then test your model:

```bash
# Full pipeline: convert to GGUF, quantize, and test
python test_model.py full ./outputs/<run-name> ElectroCom61/test/images/<test-image>.jpg

# Or run steps individually:

# 1. Convert to GGUF format
python test_model.py convert ./outputs/<run-name>

# 2. Quantize for faster inference
python test_model.py quantize ./outputs/<run-name>/model.gguf --type Q4_K_M

# 3. Test with an image
python test_model.py test ./outputs/<run-name>/model.Q4_K_M.gguf ElectroCom61/test/images/<test-image>.jpg
```

## 📊 Dataset Details

**ElectroCom61** contains:
- **2,071 images** (1,454 train, 205 test, 412 validation)
- **61 component classes** including:
  - Microcontrollers: Arduino Uno, Arduino Nano, ESP32, ESP32-CAM
  - Passive components: Resistors, Capacitors, Inductors
  - Active components: Transistors, MOSFETs, IGBTs
  - Sensors: IR, Motion, Temperature, Humidity, Gas sensors
  - Displays: LCD, OLED, 7-Segment
  - And many more!

## 📊 Benchmark Results

We evaluated the performance of our fine-tuned **Electrocom VLM** against the base **LiquidAI LFM2.5-VL-450M** on a held-out test set of 30 images from the Electronic Detection dataset.

| Model | Grounding Recall (IoU > 0.5) | Inference Speed (tok/s) |
| :--- | :---: | :---: |
| Base LFM2.5-VL-450M | 0.0% | 81.6 |
| Fine-tuned V1 (ElectroCom61) | 4.2% | 86.7 |
| **Electrocom VLM V2 (Merged)** | **31.9%** | **85.2** |

### Key Takeaways:
- **7x Accuracy Leap**: By merging the ElectroCom61 and Electronic Detection datasets, we achieved a massive improvement in grounding recall (from 4.2% to 31.9%).
- **Capability Breakthrough**: The model successfully learned to output structured JSON bounding boxes, a feature entirely missing from the base model.
- **Edge Optimized**: Maintained high inference speeds (>85 tok/s), proving that multi-dataset joint training does not sacrifice performance.

## 🎯 Training Tasks

### 1. Grounding (Object Detection)
Detect and localize components with bounding boxes.

**Example:**
```
User: Inspect the image and detect all electronic components.
      Provide result as a valid JSON:
      [{"label": str, "bbox": [x1,y1,x2,y2]}, ...].
      Coordinates must be normalized to 0-1.

Model: [{"label": "Arduino-Uno", "bbox": [0.2, 0.3, 0.6, 0.8]}, 
        {"label": "LED-Light", "bbox": [0.7, 0.1, 0.9, 0.3]}]
```

### 2. Visual Question Answering (VQA)
Answer questions about components in images.

**Example:**
```
User: How many Arduino-Uno components are visible in this image?
Model: 2
```

### 3. Captioning
Generate descriptions of electronic components.

**Example:**
```
User: Describe the electronic components visible in this image.
Model: This image shows 2 Arduino-Uno, 3 LED-Light, and 1 Breadboard.
```

## ⚙️ Configuration Files

### `configs/electrocom_multitask_modal.yaml`
- Multi-task learning (grounding + VQA + captioning)
- Runs on Modal H100
- Best for comprehensive component understanding
- Training time: ~2 hours

### `configs/electrocom_grounding_only.yaml`
- Focus on object detection only
- Runs on Modal H100
- Best for pure detection tasks
- Training time: ~1.5 hours

### `configs/electrocom_local.yaml`
- For local GPU training
- Smaller batch sizes and LoRA rank
- Requires CUDA-capable GPU with 16GB+ VRAM
- Training time: ~4-6 hours

## 🔧 Customization

### Adjust Training Parameters

Edit the YAML config files to customize:

```yaml
# Training duration
num_train_epochs: 3

# Batch size (adjust based on GPU memory)
per_device_train_batch_size: 4
gradient_accumulation_steps: 4

# Learning rate
learning_rate: 2.0e-4

# LoRA parameters (lower = less memory, faster training)
lora_r: 32
lora_alpha: 64
```

### Enable Experiment Tracking

Uncomment in the config file:
```yaml
tracker: "wandb"
run_name: "electrocom-vlm-multitask"
```

Then login to Weights & Biases:
```bash
uv run wandb login
```

## 📈 Evaluation Metrics

The model is evaluated on:
- **Grounding IoU**: Intersection over Union at 0.5 threshold
- **VQA Short Answer**: Case-insensitive substring matching
- **CIDEr**: Captioning quality metric

## 🎓 Model Architecture

**LFM2.5-VL-450M** features:
- 450M parameters
- Dynamic SigLIP2 image encoder
- LFM2.5-350M text backbone
- Supports variable image resolutions
- Optimized for edge deployment

## 💡 Tips

1. **Start with grounding-only** if you primarily need object detection
2. **Use multi-task training** for better generalization across tasks
3. **Monitor the grounding_iou metric** - aim for >0.5 for good performance
4. **Quantize to Q4_K_M** for 4x smaller model size with minimal quality loss
5. **Test on validation images** before deploying to production

## 🐛 Troubleshooting

### Modal authentication fails
```bash
modal token new
```

### Out of memory during training
- Reduce `per_device_train_batch_size` in config
- Increase `gradient_accumulation_steps` to maintain effective batch size
- Reduce `lora_r` parameter

### llama.cpp conversion fails
Make sure you're using the latest version:
```bash
cd llama.cpp
git pull
make clean && make
```

### Model outputs are poor
- Train for more epochs
- Increase learning rate slightly
- Check that images are loading correctly
- Verify bounding box coordinates are normalized (0-1)

## 📚 Resources

### Project Documentation
- **[INDEX.md](INDEX.md)** - Complete documentation index and navigation
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Project overview and results
- **[FINETUNING_GUIDE.md](FINETUNING_GUIDE.md)** - Detailed training guide with issues and fixes
- **[QUICKSTART_TESTING.md](QUICKSTART_TESTING.md)** - Quick start guide for testing
- **[TESTING_GUIDE.md](TESTING_GUIDE.md)** - Comprehensive testing documentation
- **[README_TESTING.md](README_TESTING.md)** - Testing overview and reference

### External Resources
- [Liquid AI Documentation](https://docs.liquid.ai/)
- [LFM2.5-VL-450M Model Card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)
- [leap-finetune GitHub](https://github.com/Liquid4All/leap-finetune)
- [Modal Documentation](https://modal.com/docs)
- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)

## 📝 License

- ElectroCom61 dataset: CC BY 4.0
- LFM2.5-VL-450M model: Check [model card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)
- This code: MIT License

## 🤝 Contributing

Found an issue or want to improve the training pipeline? Feel free to open an issue or submit a pull request!

## 🙏 Acknowledgments

- Liquid AI for the LFM2.5-VL-450M model
- Roboflow for the ElectroCom61 dataset
- Modal for serverless GPU infrastructure
