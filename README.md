# Fine-tune LFM2.5-VL-450M on Electronics Dataset

> **🎉 UPDATE (April 24, 2026)**: Phase 2 training is complete! By merging the **ElectroCom61** and **Electronic Detection** datasets, we achieved a **7x accuracy leap** in grounding performance. Local inference via `llama-mtmd-cli` is fully verified and working.

This project fine-tunes Liquid AI's **LFM2.5-VL-450M** vision-language model on specialized electronics datasets. The fine-tuned model can:

- **Detect and localize** electronic components with bounding boxes (grounding)
- **Answer questions** about components in images (VQA)
- **Generate descriptions** of electronic components (captioning)

## 📋 Prerequisites

- Python 3.10+
- Modal account (for cloud training)
- Hugging Face account with access to LiquidAI models
- llama.cpp (specifically `llama-mtmd-cli` for multimodal inference)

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
# Setup Modal
uv run python -m modal setup

# Login to Hugging Face
uv run huggingface-cli login
```

### 3. Start Fine-tuning (Phase 2 - Merged Dataset)

```bash
# 1. Merge the ElectroCom61 and Electronic Detection datasets on Modal
uv run python prepare_merged_dataset.py

# 2. Start the H100 training job
modal run run_merged_finetuning.py
```

## 📊 Benchmark Results (Grounding)

We evaluated the performance on a held-out test set from the **Electronic Detection** dataset.

| Model | Grounding Recall (IoU > 0.5) | Inference Speed (tok/s) |
| :--- | :---: | :---: |
| Base LFM2.5-VL-450M | 0.0% | 81.6 |
| Fine-tuned V1 (ElectroCom61 only) | 4.2% | 86.7 |
| **Fine-tuned V2 (Merged Dataset)** | **31.9%** | **85.2** |

### Key Takeaways:
- **Accuracy Leap**: Joint training on merged datasets increased grounding recall by over **700%** compared to V1.
- **Capability Breakthrough**: The model successfully learned to output structured JSON bounding boxes, a feature the base model lacks.
- **Efficiency**: Maintained high inference speeds (>85 tok/s), ideal for real-time edge applications.

## 🚀 Local Inference with llama.cpp

The model is optimized for edge deployment using GGUF format.

### 1. Download Model & Projector
```bash
# Download our fine-tuned GGUF
hf download erikku-sama/lfm2-electronics-vlm-v2 electrocom-vlm-v2-f16.gguf --local-dir .

# Download the official vision projector
hf download LiquidAI/LFM2.5-VL-450M-GGUF mmproj-LFM2.5-VL-450m-F16.gguf --local-dir .
```

### 2. Run with `llama-mtmd-cli`
For LFM2.5-VL, you **must** use the `llama-mtmd-cli` tool (part of the standard llama.cpp build) to handle image inputs and chat templates correctly.

```bash
llama-mtmd-cli \
  --model electrocom-vlm-v2-f16.gguf \
  --mmproj mmproj-LFM2.5-VL-450m-F16.gguf \
  --image your_test_image.jpg \
  -p "Inspect the image and detect all electronic components. Provide result as a valid JSON: [{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1." \
  --temp 0.1 \
  --jinja
```

> **Note**: The `--jinja` flag is critical as it applies the specific chat template the model was trained with.

## 🎯 Training Tasks

### Grounding (Object Detection)
Detect and localize components with bounding boxes.

**Input Prompt:**
`Inspect the image and detect all electronic components. Provide result as a valid JSON: [{"label": str, "bbox": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1.`

**Output Example:**
`[{"label": "Arduino-Uno", "bbox": [0.2, 0.3, 0.6, 0.8]}, {"label": "LED-Light", "bbox": [0.7, 0.1, 0.9, 0.3]}]`

## ⚙️ Project Structure

- `prepare_merged_dataset.py`: Script to combine datasets on Modal volume.
- `run_merged_finetuning.py`: Modal script to launch H100 training.
- `archive/phase2_finetuning/`: Contains all development scripts, debug logs, and benchmark reports from the Phase 2 breakthrough.

## 🎓 Model Architecture

**LFM2.5-VL-450M** features a dynamic SigLIP2 image encoder and an LFM2.5-350M text backbone. It is specifically designed for high-performance visual reasoning on edge devices.

## 📝 License

- Training Code: MIT
- Model: Subject to Liquid AI License
- Datasets: CC BY 4.0 (ElectroCom61)

## 🙏 Acknowledgments

- [Liquid AI](https://liquid.ai) for the LFM2.5-VL architecture.
- [Roboflow](https://roboflow.com) for the source datasets.
- [Modal](https://modal.com) for the serverless GPU infrastructure.
