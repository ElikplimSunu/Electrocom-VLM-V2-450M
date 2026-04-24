# ElectroCom61 Model Testing - Complete Guide

## 📋 Overview

You've successfully fine-tuned LFM2.5-VL-450M on the ElectroCom61 dataset. Now it's time to test it!

## 🚀 Quick Start (3 Commands)

```bash
# 1. Download and convert model
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
./download_and_convert.sh

# 2. Copy scripts and test
cp test_electrocom.sh batch_test.sh /Users/macbookpro/Documents/Coding/test-ai-model/
cd /Users/macbookpro/Documents/Coding/test-ai-model

# 3. Run a test
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding
```

## 📁 Files Created

### Scripts (in this directory)
- ✅ `download_and_convert.sh` - Downloads model from Modal and converts to GGUF
- ✅ `test_electrocom.sh` - Tests single images
- ✅ `batch_test.sh` - Tests multiple images
- ✅ `TESTING_GUIDE.md` - Detailed testing documentation
- ✅ `QUICKSTART_TESTING.md` - Quick reference guide
- ✅ `FINETUNING_GUIDE.md` - Complete fine-tuning documentation

### Model Files (created in test directory)
After running `download_and_convert.sh`:
- `electrocom-vlm-f16.gguf` - Full precision model (~900 MB)
- `electrocom-vlm-q4_k_m.gguf` - Quantized model (~250 MB, recommended)
- `electrocom_vision.mmproj` - Vision projector (~150 MB)

## 🎯 What You Can Do

### 1. Grounding (Bounding Box Detection)
```bash
./test_electrocom.sh image.jpg grounding
```
**Output**: `The component is located at <box>[[x1,y1,x2,y2]]</box>`

### 2. Component Identification
```bash
./test_electrocom.sh image.jpg identify
```
**Output**: Component type and category

### 3. Detailed Description
```bash
./test_electrocom.sh image.jpg caption
```
**Output**: Detailed description of the component

### 4. Visual Question Answering
```bash
./test_electrocom.sh image.jpg vqa
```
**Output**: Answers about component characteristics and applications

### 5. Batch Testing
```bash
./batch_test.sh 20  # Test 20 images
```
**Output**: Results saved to `./test_results/`

## 📊 Your Training Results

```
✅ Training completed successfully!
   - Final training loss: 0.743
   - Final eval loss: 0.769
   - Training time: 4 minutes
   - Cost: ~$0.27
   - Model: LFM2.5-VL-450M + LoRA (r=32)
```

## 🔧 Technical Details

### Model Architecture
- **Base**: LFM2.5-VL-450M (450M parameters)
- **Fine-tuning**: LoRA (r=32, alpha=64)
- **Dataset**: 1,454 training images, 205 validation images
- **Task**: Visual grounding of electronic components

### Conversion Pipeline
```
Modal Volume (PyTorch)
    ↓
F16 GGUF (~900 MB)
    ↓
Q4_K_M GGUF (~250 MB) ← Recommended for testing
```

### Chat Template (LFM2.5-VL)
```
<|im_start|>system
You are a helpful assistant specialized in detecting electronic components.
<|im_end|>
<|im_start|>user
<image>
Locate the electronic component in this image.
<|im_end|>
<|im_start|>assistant
```

## 📖 Documentation

### For Quick Testing
→ Read `QUICKSTART_TESTING.md`

### For Detailed Testing
→ Read `TESTING_GUIDE.md`

### For Training Details
→ Read `FINETUNING_GUIDE.md`

## 🐛 Troubleshooting

### Model files not found
```bash
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
./download_and_convert.sh
```

### llama-cli not found
```bash
# Check installation
which llama-cli
ls /usr/local/Cellar/llama.cpp/8680/bin/llama-cli

# Add to PATH
export PATH="/usr/local/Cellar/llama.cpp/8680/bin:$PATH"
```

### Poor results
```bash
# Try lower temperature in test_electrocom.sh
--temp 0.05  # Instead of 0.1

# Or use full precision model
-m electrocom-vlm-f16.gguf  # Instead of q4_k_m
```

## 🎓 Next Steps

### 1. Evaluate Performance
- Calculate mAP (mean Average Precision)
- Measure IoU (Intersection over Union)
- Compare with base model

### 2. Visualize Results
- Draw predicted bounding boxes on images
- Create comparison visualizations
- Generate evaluation report

### 3. Deploy
- Create REST API endpoint
- Build web interface
- Package for mobile/edge devices

### 4. Iterate
- Analyze failure cases
- Fine-tune further if needed
- Expand training dataset

## 💡 Tips

### For Faster Inference
- Use Q4_K_M model (default)
- Reduce context: `-c 1024`
- Reduce tokens: `-n 128`

### For Better Quality
- Use F16 model
- Lower temperature: `--temp 0.05`
- Increase tokens: `-n 512`

### For Batch Processing
- Use `batch_test.sh`
- Process in parallel
- Save results to files

## 📞 Support

If you need help:
1. Check the troubleshooting sections in the guides
2. Verify llama.cpp installation
3. Test with base model first
4. Review the example commands

## 🎉 Success Checklist

- [x] Model trained successfully (4 minutes, $0.27)
- [x] Model downloaded from Modal
- [x] Converted to GGUF format
- [x] Testing scripts created
- [x] Documentation complete
- [ ] Run first test
- [ ] Batch test on validation set
- [ ] Evaluate performance metrics
- [ ] Deploy to production

## 📚 File Reference

```
electronics-ai/claude/
├── run_finetuning_modal.py          # Modal training script
├── prepare_leap_dataset.py          # Dataset preparation
├── download_and_convert.sh          # Model download & conversion ⭐
├── test_electrocom.sh               # Single image testing ⭐
├── batch_test.sh                    # Batch testing ⭐
├── FINETUNING_GUIDE.md             # Training documentation
├── TESTING_GUIDE.md                # Testing documentation
├── QUICKSTART_TESTING.md           # Quick reference
└── README_TESTING.md               # This file

test-ai-model/
├── electrocom-vlm-f16.gguf         # Full precision model
├── electrocom-vlm-q4_k_m.gguf      # Quantized model ⭐
├── electrocom_vision.mmproj        # Vision projector
├── test_electrocom.sh              # Testing script (copy here)
├── batch_test.sh                   # Batch script (copy here)
└── test_results/                   # Test outputs
```

## 🚀 Ready to Test!

You're all set! Start with:

```bash
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
./download_and_convert.sh
```

Then follow the prompts. Good luck! 🎊
