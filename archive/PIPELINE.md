# Fine-tuning Pipeline Overview

## Complete Workflow

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ELECTROCOM61 DATASET                         │
│                                                                      │
│  📁 2,071 images (YOLO format)                                      │
│  📊 61 component classes                                            │
│  🏷️  Bounding box annotations                                       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      DATA PREPARATION STEP                           │
│                   (prepare_electrocom.py)                           │
│                                                                      │
│  Input:  YOLO format (class_id x_center y_center width height)     │
│  Output: JSONL format (image + conversation pairs)                 │
│                                                                      │
│  Creates 3 task types:                                              │
│  ├─ 🎯 Grounding:  Detect components with bounding boxes           │
│  ├─ ❓ VQA:        Answer questions about components               │
│  └─ 📝 Captioning: Describe components in natural language         │
│                                                                      │
│  Options:                                                            │
│  • Local processing (--task all)                                    │
│  • Modal cloud processing (--task all --modal)                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         TRAINING DATA                                │
│                                                                      │
│  📄 electrocom_grounding_train.jsonl  (1,454 samples)              │
│  📄 electrocom_grounding_eval.jsonl   (205 samples)                │
│  📄 electrocom_vqa_train.jsonl        (1,454 samples)              │
│  📄 electrocom_vqa_eval.jsonl         (205 samples)                │
│  📄 electrocom_caption_train.jsonl    (1,454 samples)              │
│  📄 electrocom_caption_eval.jsonl     (205 samples)                │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      FINE-TUNING STEP                                │
│                    (leap-finetune)                                  │
│                                                                      │
│  Base Model: LiquidAI/LFM2.5-VL-450M                               │
│  Method:     LoRA (Low-Rank Adaptation)                            │
│  Hardware:   H100 GPU (Modal) or Local GPU                         │
│  Duration:   1-2 hours                                              │
│                                                                      │
│  Configuration Options:                                              │
│  ├─ Multi-task (grounding + VQA + captioning)                      │
│  ├─ Grounding-only (object detection focus)                        │
│  └─ Local training (your own GPU)                                  │
│                                                                      │
│  Training Process:                                                   │
│  1. Load base model                                                 │
│  2. Add LoRA adapters                                               │
│  3. Train on prepared data                                          │
│  4. Evaluate on test set                                            │
│  5. Save checkpoints                                                │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      FINE-TUNED MODEL                                │
│                                                                      │
│  📦 Model checkpoint (~1.8 GB)                                      │
│  🎯 Specialized for electronic component detection                  │
│  📊 Evaluation metrics:                                             │
│     • Grounding IoU: 0.5-0.7                                        │
│     • VQA Accuracy: 70-85%                                          │
│     • Captioning CIDEr: varies                                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      CONVERSION STEP                                 │
│                    (test_model.py convert)                          │
│                                                                      │
│  Convert to GGUF format for llama.cpp                               │
│  • Enables CPU inference                                            │
│  • Cross-platform compatibility                                     │
│  • Optimized for edge deployment                                    │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      QUANTIZATION STEP                               │
│                    (test_model.py quantize)                         │
│                                                                      │
│  Reduce model size for faster inference:                            │
│  • Q4_K_M: ~450 MB (recommended, 4x smaller)                        │
│  • Q5_K_M: ~550 MB (better quality)                                 │
│  • Q8_0:   ~900 MB (minimal quality loss)                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      DEPLOYMENT OPTIONS                              │
│                                                                      │
│  1️⃣  llama.cpp CLI                                                 │
│     • Command-line inference                                        │
│     • Batch processing                                              │
│     • Scripting and automation                                      │
│                                                                      │
│  2️⃣  Python API (transformers)                                     │
│     • Direct model access                                           │
│     • Custom inference logic                                        │
│     • Integration with other tools                                  │
│                                                                      │
│  3️⃣  REST API Server                                               │
│     • HTTP endpoints                                                │
│     • Multi-client support                                          │
│     • Production deployment                                         │
│                                                                      │
│  4️⃣  Real-time Processing                                          │
│     • Webcam/video stream                                           │
│     • Live component detection                                      │
│     • Interactive applications                                      │
│                                                                      │
│  5️⃣  Edge Deployment                                               │
│     • Raspberry Pi                                                  │
│     • Mobile devices                                                │
│     • Embedded systems                                              │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Flow Details

### 1. YOLO to JSONL Conversion

**Input (YOLO format):**
```
54 0.41171875 0.7296875 0.15078125 0.24296875
39 0.55 0.875 0.0453125 0.08046875
```

**Output (JSONL format):**
```json
{
  "image": "path/to/image.jpg",
  "conversations": [
    {
      "from": "human",
      "value": "Inspect the image and detect all electronic components..."
    },
    {
      "from": "gpt",
      "value": "[{\"label\": \"Soil-Moisture-Sensor\", \"bbox\": [0.33, 0.58, 0.48, 0.82]}, ...]"
    }
  ]
}
```

### 2. Training Configuration Flow

```
Config YAML
    ↓
leap-finetune
    ↓
Load base model (LFM2.5-VL-450M)
    ↓
Add LoRA adapters (rank 32)
    ↓
Training loop:
  ├─ Forward pass
  ├─ Compute loss
  ├─ Backward pass
  ├─ Update LoRA weights
  └─ Evaluate every N steps
    ↓
Save checkpoint
```

### 3. Inference Pipeline

```
Input Image
    ↓
Preprocess (resize, normalize)
    ↓
Encode image (SigLIP2)
    ↓
Combine with text prompt
    ↓
Generate response (LFM2.5-350M)
    ↓
Parse output (JSON for detection)
    ↓
Post-process (visualize, save)
```

## Task-Specific Pipelines

### Grounding (Object Detection)

```
Image → Model → JSON with bounding boxes
                    ↓
              Parse coordinates
                    ↓
              Draw on image
                    ↓
              Visualize results
```

**Example:**
```
Input:  "Detect all components"
Output: [{"label": "Arduino-Uno", "bbox": [0.2, 0.3, 0.6, 0.8]}]
```

### Visual Question Answering

```
Image + Question → Model → Text answer
                              ↓
                        Extract answer
                              ↓
                        Return result
```

**Example:**
```
Input:  "How many LEDs are visible?"
Output: "3"
```

### Captioning

```
Image → Model → Natural language description
                    ↓
              Format caption
                    ↓
              Return text
```

**Example:**
```
Input:  "Describe the components"
Output: "This image shows 1 Arduino-Uno, 3 LED-Light, and 2 Resistor."
```

## Resource Requirements

### Data Preparation
- **CPU**: 2+ cores
- **RAM**: 4 GB
- **Storage**: 15 GB (dataset + outputs)
- **Time**: 5-10 minutes (local), 2-5 minutes (Modal)

### Training
- **GPU**: H100 (Modal) or 16GB+ VRAM (local)
- **RAM**: 32 GB
- **Storage**: 20 GB (model + checkpoints)
- **Time**: 1-2 hours (H100), 4-6 hours (local GPU)

### Inference
- **CPU**: 4+ cores (for CPU inference)
- **GPU**: Optional, 4GB+ VRAM
- **RAM**: 8 GB (Q4_K_M), 16 GB (full model)
- **Storage**: 500 MB (quantized), 2 GB (full)
- **Speed**: 0.1-5 seconds per image

## Optimization Strategies

### For Training Speed
1. Use Modal H100 (fastest)
2. Increase batch size (if memory allows)
3. Reduce image resolution
4. Use smaller LoRA rank
5. Train on grounding-only task

### For Inference Speed
1. Quantize to Q4_K_M
2. Use GPU acceleration
3. Batch process images
4. Reduce image resolution
5. Cache model in memory

### For Model Quality
1. Train for more epochs
2. Use multi-task learning
3. Increase LoRA rank
4. Use larger batch size
5. Tune learning rate

### For Memory Efficiency
1. Use LoRA (vs full fine-tuning)
2. Reduce batch size
3. Use gradient accumulation
4. Quantize model
5. Use smaller image size

## Monitoring and Debugging

### During Training
```
Watch metrics:
├─ Training loss (should decrease)
├─ Evaluation loss (should decrease)
├─ Grounding IoU (should increase)
├─ VQA accuracy (should increase)
└─ Learning rate (follows schedule)

Check logs:
├─ modal app logs (for Modal)
├─ wandb dashboard (if enabled)
└─ Terminal output
```

### During Inference
```
Monitor:
├─ Inference time per image
├─ Memory usage
├─ Detection accuracy
└─ Output format correctness

Debug:
├─ Print model outputs
├─ Visualize detections
├─ Compare with ground truth
└─ Check prompt formatting
```

## Success Criteria

### Training Success
- ✅ Loss decreases steadily
- ✅ Grounding IoU > 0.5
- ✅ VQA accuracy > 70%
- ✅ No overfitting (train/eval gap small)
- ✅ Checkpoints saved successfully

### Inference Success
- ✅ Model loads without errors
- ✅ Generates valid JSON for detection
- ✅ Bounding boxes are reasonable
- ✅ Component labels are correct
- ✅ Inference time is acceptable

### Deployment Success
- ✅ Model runs on target hardware
- ✅ Meets latency requirements
- ✅ Handles edge cases gracefully
- ✅ Integrates with existing systems
- ✅ Scales to required throughput

---

**Next Steps:** Follow the [README.md](README.md) for detailed setup instructions!
