# Quick Start: Testing Your Fine-tuned Model

## TL;DR - Run These Commands

```bash
# 1. Make scripts executable
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
chmod +x download_and_convert.sh test_electrocom.sh batch_test.sh

# 2. Download and convert model (one-time setup, ~5 minutes)
./download_and_convert.sh

# 3. Copy test script to test directory
cp test_electrocom.sh batch_test.sh /Users/macbookpro/Documents/Coding/test-ai-model/

# 4. Test a single image
cd /Users/macbookpro/Documents/Coding/test-ai-model
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding

# 5. Batch test (optional)
./batch_test.sh 10
```

## What Each Script Does

### 1. `download_and_convert.sh`
**Purpose**: Downloads your fine-tuned model from Modal and converts it to GGUF format

**What it does**:
- Downloads model from Modal volume
- Converts to F16 GGUF format (~900 MB)
- Quantizes to Q4_K_M format (~250 MB, faster inference)
- Extracts or downloads vision projector (mmproj)

**Run once**: Takes ~5 minutes, creates files in `/Users/macbookpro/Documents/Coding/test-ai-model/`

### 2. `test_electrocom.sh`
**Purpose**: Test a single image with your model

**Usage**:
```bash
./test_electrocom.sh <image_path> [task_type]
```

**Task types**:
- `grounding` - Detect and locate components (bounding boxes)
- `caption` - Describe the component
- `vqa` - Answer questions about the component
- `identify` - Identify component type

**Example**:
```bash
./test_electrocom.sh component.jpg grounding
```

### 3. `batch_test.sh`
**Purpose**: Test multiple images automatically

**Usage**:
```bash
./batch_test.sh [num_images]
```

**What it does**:
- Tests N images from test set (default: 10)
- Runs both grounding and identification tasks
- Saves results to `./test_results/`
- Generates summary report

**Example**:
```bash
./batch_test.sh 20  # Test 20 images
```

## Step-by-Step Guide

### Step 1: Setup (One-time)

```bash
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude

# Make scripts executable
chmod +x download_and_convert.sh test_electrocom.sh batch_test.sh

# Download and convert model
./download_and_convert.sh
```

**Expected output**:
```
========================================
ElectroCom61 Model Setup
========================================

Step 1: Downloading model from Modal...
✓ Model downloaded

Step 2: Converting to F16 GGUF...
✓ F16 GGUF created: electrocom-vlm-f16.gguf
-rw-r--r--  1 user  staff   900M Apr 20 22:30 electrocom-vlm-f16.gguf

Step 3: Quantizing to Q4_K_M...
✓ Q4_K_M GGUF created: electrocom-vlm-q4_k_m.gguf
-rw-r--r--  1 user  staff   250M Apr 20 22:32 electrocom-vlm-q4_k_m.gguf

Step 4: Setting up vision projector (mmproj)...
✓ Vision projector extracted from fine-tuned model
-rw-r--r--  1 user  staff   150M Apr 20 22:33 electrocom_vision.mmproj

========================================
✓ Setup Complete!
========================================
```

### Step 2: Copy Scripts to Test Directory

```bash
cp test_electrocom.sh batch_test.sh /Users/macbookpro/Documents/Coding/test-ai-model/
cd /Users/macbookpro/Documents/Coding/test-ai-model
chmod +x test_electrocom.sh batch_test.sh
```

### Step 3: Test Single Image

```bash
# Test with grounding task (bounding box detection)
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding
```

**Expected output**:
```
========================================
ElectroCom61 Fine-tuned Model Test
========================================
Image: IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg
Task:  grounding
Model: electrocom-vlm-q4_k_m.gguf

Running inference...

The component is located at <box>[[245,180,420,350]]</box>

========================================
```

### Step 4: Try Different Tasks

```bash
# Identify the component
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg identify

# Get a detailed description
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg caption

# Ask questions about it
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg vqa
```

### Step 5: Batch Testing

```bash
# Test 10 images
./batch_test.sh 10
```

**Expected output**:
```
========================================
ElectroCom61 Batch Testing
========================================

Testing 10 images...
Output directory: ./test_results

[1/10] Testing: IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg
   ✓ Results saved

[2/10] Testing: IMG20240219113831_jpg.rf.ed5be8ce7f85c63010b471366a38e691.jpg
   ✓ Results saved

...

========================================
Batch Testing Complete!
========================================

Results saved in: ./test_results/
```

### Step 6: Review Results

```bash
# View summary
cat ./test_results/SUMMARY.txt

# View specific result
cat ./test_results/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363_grounding.txt

# List all results
ls -lh ./test_results/
```

## Comparing with Ground Truth

Your test images have ground truth labels in YOLO format:

```bash
# Ground truth location
../electronics-ai/claude/ElectroCom61/test/labels/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.txt

# Format: class_id x_center y_center width height (normalized 0-1)
# Example: 0 0.5 0.5 0.3 0.4
```

To compare:
1. Read ground truth from `.txt` file
2. Convert normalized coordinates to pixels
3. Compare with model's predicted bounding box
4. Calculate IoU (Intersection over Union)

## Troubleshooting

### "Model file not found"
```bash
# Run setup script first
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude
./download_and_convert.sh
```

### "Image not found"
```bash
# Use absolute path or correct relative path
./test_electrocom.sh /full/path/to/image.jpg grounding
```

### "llama-cli: command not found"
```bash
# Check llama.cpp installation
which llama-cli
ls /usr/local/Cellar/llama.cpp/8680/bin/llama-cli

# Add to PATH if needed
export PATH="/usr/local/Cellar/llama.cpp/8680/bin:$PATH"
```

### Poor results / No bounding boxes
```bash
# Try lower temperature
# Edit test_electrocom.sh and change:
--temp 0.05  # Instead of 0.1

# Or try different prompt
# Edit the USER_MSG in test_electrocom.sh
```

### Out of memory
```bash
# Use smaller context
# Edit test_electrocom.sh and change:
-c 1024  # Instead of 2048
-n 128   # Instead of 256
```

## Performance Tips

### Faster Inference
- Use Q4_K_M model (already default)
- Reduce context size: `-c 1024`
- Reduce max tokens: `-n 128`

### Better Quality
- Use F16 model: `-m electrocom-vlm-f16.gguf`
- Lower temperature: `--temp 0.05`
- Increase tokens: `-n 512`

### Batch Processing
- Process multiple images in parallel
- Save results to files
- Use batch_test.sh for automation

## Next Steps

1. **Evaluate Performance**
   - Calculate mAP (mean Average Precision)
   - Measure IoU for bounding boxes
   - Compare with base model

2. **Visualize Results**
   - Draw predicted boxes on images
   - Create side-by-side comparisons
   - Generate evaluation report

3. **Deploy**
   - Create API endpoint
   - Build web interface
   - Package for mobile

4. **Iterate**
   - Analyze failure cases
   - Fine-tune further if needed
   - Expand dataset

## Example Workflow

```bash
# Complete workflow from scratch
cd /Users/macbookpro/Documents/Coding/electronics-ai/claude

# 1. Setup (one-time)
chmod +x *.sh
./download_and_convert.sh

# 2. Copy to test directory
cp test_electrocom.sh batch_test.sh /Users/macbookpro/Documents/Coding/test-ai-model/
cd /Users/macbookpro/Documents/Coding/test-ai-model

# 3. Quick test
./test_electrocom.sh ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding

# 4. Batch test
./batch_test.sh 20

# 5. Review results
cat ./test_results/SUMMARY.txt
ls ./test_results/

# 6. Compare with ground truth
cat ../electronics-ai/claude/ElectroCom61/test/labels/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.txt
```

## Files Created

After running setup, you'll have:

```
/Users/macbookpro/Documents/Coding/test-ai-model/
├── electrocom-vlm-f16.gguf          # Full precision model (~900 MB)
├── electrocom-vlm-q4_k_m.gguf       # Quantized model (~250 MB) ⭐
├── electrocom_vision.mmproj         # Vision projector (~150 MB)
├── test_electrocom.sh               # Single image test script
├── batch_test.sh                    # Batch testing script
└── test_results/                    # Test results directory
    ├── SUMMARY.txt
    ├── *_grounding.txt
    └── *_identify.txt
```

## Support

If you encounter issues:
1. Check TESTING_GUIDE.md for detailed troubleshooting
2. Verify llama.cpp installation: `llama-cli --version`
3. Check model files exist: `ls -lh *.gguf *.mmproj`
4. Try with base model first to verify setup

## References

- Full guide: `TESTING_GUIDE.md`
- Training guide: `FINETUNING_GUIDE.md`
- llama.cpp: https://github.com/ggerganov/llama.cpp
- LFM2.5-VL: https://huggingface.co/LiquidAI/LFM2.5-VL-450M
