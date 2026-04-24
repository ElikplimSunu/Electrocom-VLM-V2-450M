# ElectroCom61 Model Testing - CORRECTED Guide

## ⚠️ IMPORTANT UPDATE

After reviewing the [Liquid AI Cookbook](https://github.com/Liquid4All/cookbook) and official documentation, the testing approach has been corrected.

## The Issue with llama.cpp Conversion

**Original approach (INCORRECT)**:
- Convert fine-tuned model to GGUF
- Extract mmproj separately
- Use `llama-cli -m model.gguf --mmproj vision.mmproj`

**Why it doesn't work**:
- LFM2.5-VL uses a different architecture than standard VLMs
- The official GGUF models use `llama-mtmd-cli` (multimodal CLI)
- Fine-tuned models may not convert correctly to GGUF format
- The mmproj extraction approach is for models like LLaVA, not LFM2.5-VL

## ✅ CORRECT Testing Approaches

### Option 1: PyTorch/Transformers (RECOMMENDED)

This is the most reliable way to test your fine-tuned model.

**Setup**:
```bash
pip install torch transformers pillow
```

**Usage**:
```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch

# Load fine-tuned model
model_path = "./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347"
model = AutoModelForVision2Seq.from_pretrained(model_path)
processor = AutoProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")

# Load image
image = Image.open("component.jpg")

# Prepare prompt
messages = [
    {"role": "system", "content": "You are a helpful assistant specialized in detecting electronic components."},
    {"role": "user", "content": "<image>\nLocate the electronic component in this image."}
]
text = processor.apply_chat_template(messages, add_generation_prompt=True)

# Run inference
inputs = processor(images=image, text=text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256)
result = processor.decode(outputs[0], skip_special_tokens=True)
print(result)
```

**We've created a script for this**:
```bash
python test_electrocom_pytorch.py \
  ./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347 \
  ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \
  --task grounding
```

### Option 2: Official GGUF Models (Base Model Only)

If you want to test with llama.cpp, use the official pre-converted models:

```bash
# Install llama.cpp with multimodal support
# (requires latest version with llama-mtmd-cli)

# Test with official GGUF
llama-mtmd-cli -hf LiquidAI/LFM2.5-VL-450M-GGUF:Q4_0 \
  --image component.jpg \
  -p "Locate the electronic component"
```

**Note**: This tests the BASE model, not your fine-tuned version.

### Option 3: ONNX Export (For Production Deployment)

Convert to ONNX for cross-platform deployment:

```bash
# Export to ONNX
python -m transformers.onnx \
  --model=./electrocom-vlm-outputs/... \
  --feature=vision2seq-lm \
  onnx/

# Use with ONNX Runtime
# (requires additional setup)
```

### Option 4: LEAP SDK (For Mobile/Edge)

For deployment on mobile or edge devices:

```bash
# Create LEAP bundle
leap-bundle create ./electrocom-vlm-outputs/...

# Deploy to iOS/Android using LEAP SDK
# See: https://leap.liquid.ai/docs/edge-sdk/overview
```

## 📊 Comparison of Approaches

| Approach | Pros | Cons | Use Case |
|----------|------|------|----------|
| **PyTorch** | ✅ Works with fine-tuned model<br>✅ Full feature support<br>✅ Easy to debug | ❌ Requires Python<br>❌ Larger memory footprint | Development, testing, validation |
| **Official GGUF** | ✅ Fast inference<br>✅ Low memory<br>✅ CPU-friendly | ❌ Base model only<br>❌ No fine-tuned support | Baseline comparison |
| **ONNX** | ✅ Cross-platform<br>✅ Production-ready<br>✅ Optimized | ❌ Complex setup<br>❌ Limited debugging | Production deployment |
| **LEAP SDK** | ✅ Mobile/edge optimized<br>✅ Easy API<br>✅ Multi-platform | ❌ Requires SDK setup<br>❌ Platform-specific | Mobile/edge deployment |

## 🎯 Recommended Workflow

### 1. Development & Testing
```bash
# Use PyTorch for testing fine-tuned model
python test_electrocom_pytorch.py <model_path> <image_path> --task grounding
```

### 2. Baseline Comparison
```bash
# Compare with base model using official GGUF
llama-mtmd-cli -hf LiquidAI/LFM2.5-VL-450M-GGUF:Q4_0 --image <image_path>
```

### 3. Production Deployment
```bash
# Option A: ONNX for servers/cloud
python -m transformers.onnx --model=<model_path> onnx/

# Option B: LEAP SDK for mobile/edge
leap-bundle create <model_path>
```

## 📝 Updated Scripts

### test_electrocom_pytorch.py ✅
**Status**: Created and ready to use  
**Purpose**: Test fine-tuned model with PyTorch  
**Usage**: See Option 1 above

### download_and_convert.sh ⚠️
**Status**: Updated with correct information  
**Purpose**: Downloads model and explains testing options  
**Note**: No longer attempts GGUF conversion

### test_electrocom.sh ❌
**Status**: Deprecated  
**Reason**: Based on incorrect llama.cpp approach  
**Alternative**: Use `test_electrocom_pytorch.py` instead

## 🔧 Quick Start (Corrected)

```bash
# 1. Download fine-tuned model from Modal
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
modal volume get electrocom-vlm /data/outputs ./electrocom-vlm-outputs

# 2. Install dependencies
pip install torch transformers pillow

# 3. Test with PyTorch script
python test_electrocom_pytorch.py \
  ./electrocom-vlm-outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347 \
  ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \
  --task grounding

# 4. (Optional) Compare with base model
# Install llama.cpp with multimodal support first
llama-mtmd-cli -hf LiquidAI/LFM2.5-VL-450M-GGUF:Q4_0 \
  --image ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg
```

## 📚 References

### Official Documentation
- [LFM2.5-VL Model Card](https://huggingface.co/LiquidAI/LFM2.5-VL-450M)
- [LFM2.5-VL GGUF (Base Model)](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF)
- [Liquid AI Cookbook](https://github.com/Liquid4All/cookbook)
- [Satellite VLM Example](https://github.com/Liquid4All/cookbook/tree/main/examples/satellite-vlm)
- [LEAP SDK Documentation](https://leap.liquid.ai/docs/edge-sdk/overview)

### Community Examples
- [Image Classification with Local VLMs](https://github.com/Paulescu/image-classification-with-local-vlms)
- [Food Images Fine-tuning](https://github.com/benitomartin/food-images-finetuning)

## ❓ FAQ

### Q: Can I convert my fine-tuned model to GGUF?
**A**: The standard llama.cpp conversion may not work correctly for LFM2.5-VL. Use PyTorch for testing or ONNX for deployment.

### Q: Why doesn't the mmproj extraction work?
**A**: LFM2.5-VL uses a different architecture than models like LLaVA. The mmproj approach is specific to certain VLM architectures.

### Q: How do I test on CPU?
**A**: Use the PyTorch script with `device="cpu"` or use the official GGUF base model with `llama-mtmd-cli`.

### Q: What about quantization?
**A**: For fine-tuned models, use ONNX quantization or LEAP SDK. The official GGUF base model already has quantized versions (Q4_0, Q8_0, etc.).

### Q: Can I use llama.cpp at all?
**A**: Yes, but only with the official pre-converted GGUF models (base model, not fine-tuned). Use `llama-mtmd-cli`, not `llama-cli`.

## 🎓 Key Takeaways

1. ✅ **Use PyTorch** for testing fine-tuned models
2. ✅ **Use official GGUF** for baseline comparison
3. ✅ **Use ONNX or LEAP SDK** for production deployment
4. ❌ **Don't try** standard llama.cpp conversion for LFM2.5-VL
5. ❌ **Don't use** mmproj extraction approach

## 📞 Support

If you encounter issues:
1. Check this corrected guide first
2. Review the [Liquid AI Cookbook](https://github.com/Liquid4All/cookbook)
3. Join the [Liquid AI Discord](https://discord.com/invite/liquid-ai)
4. Check the [official documentation](https://docs.liquid.ai/)

---

**Last Updated**: April 21, 2026  
**Status**: Corrected based on official documentation  
**Recommended Approach**: PyTorch testing → ONNX/LEAP deployment
