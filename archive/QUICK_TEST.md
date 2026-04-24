# Quick Test Guide - ElectroCom61 Model

## Step 1: Download Model (Choose One Method)

### Method A: Download Merged Model (Recommended)
```bash
# Find and download the merged model (has lora_m in the name)
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347" \
  ./finetuned-model
```

### Method B: Download Latest Checkpoint
```bash
# Download the latest checkpoint (checkpoint-270)
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_a-20260420_222347/checkpoint-270" \
  ./finetuned-model
```

## Step 2: Install PyTorch (macOS)

```bash
# For macOS with Apple Silicon (M1/M2/M3)
pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cpu

# For macOS with Intel
pip3 install torch torchvision

# Install other dependencies
pip3 install transformers pillow accelerate
```

## Step 3: Test the Model

```bash
# Find the actual model path
find ./finetuned-model -name "config.json" -type f

# Use that path with the test script
python3 test_electrocom_pytorch.py \
  ./finetuned-model \
  ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \
  --task grounding
```

## Troubleshooting

### Issue: "No module named 'torch'"

**Solution for macOS**:
```bash
# Try the nightly build (works better on macOS)
pip3 install --pre torch --index-url https://download.pytorch.org/whl/nightly/cpu
```

### Issue: "No such file or directory" for model

**Check what was downloaded**:
```bash
ls -R ./finetuned-model/
find ./finetuned-model -name "config.json"
```

**The model directory should contain**:
- `config.json`
- `model.safetensors` or `pytorch_model.bin`
- `preprocessor_config.json`
- `tokenizer_config.json`

### Issue: Modal download fails

**List available models**:
```bash
modal volume ls electrocom-vlm /outputs/electrocom-vlm
```

**Download specific directory**:
```bash
# Replace the timestamp with your actual training run
modal volume get electrocom-vlm \
  "/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-YOURTIMESTAMP" \
  ./finetuned-model
```

## Alternative: Test Without Downloading

If download is problematic, you can test directly from the Modal volume using a Modal function:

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
    import torch
    
    model_path = "/model/outputs/electrocom-vlm/LFM2.5-VL-450M-vlm_sft-leap_elect-all-lr0.0002-w0p0-lora_m-20260420_222347"
    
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
    result = processor.decode(outputs[0], skip_special_tokens=True)
    
    return result

@app.local_entrypoint()
def main(image_path: str):
    result = test_model.remote(image_path)
    print(result)
```

Run with:
```bash
modal run test_on_modal.py --image-path ./ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg
```

## Summary

**Recommended workflow**:
1. Download merged model from Modal
2. Install PyTorch with nightly build for macOS
3. Test with `test_electrocom_pytorch.py`

**If that fails**:
- Test directly on Modal (no download needed)
- Or use the base model for comparison

**For production**:
- Export to ONNX
- Or use LEAP SDK for mobile/edge deployment
