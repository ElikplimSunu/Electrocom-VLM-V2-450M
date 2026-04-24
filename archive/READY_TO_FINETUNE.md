# ✅ Ready to Fine-tune!

## Data Preparation Complete

### Generated Files:
```
data/
├── electrocom_grounding_train.jsonl  (1,454 samples, 1.4 MB)
├── electrocom_grounding_eval.jsonl   (205 samples, 198 KB)
├── electrocom_vqa_train.jsonl        (1,454 samples, 344 KB)
├── electrocom_vqa_eval.jsonl         (205 samples, 48 KB)
├── electrocom_caption_train.jsonl    (1,454 samples, 495 KB)
└── electrocom_caption_eval.jsonl     (205 samples, 70 KB)

Total: 4,977 samples across all tasks
```

## Fine-tuning Options

You have **3 options** for fine-tuning:

### Option 1: Modal Cloud Training (Recommended - No Local GPU Required)

**Pros:**
- No local GPU needed
- Fast H100 GPU
- $30 free credit for new users
- Training time: 1-2 hours
- Cost: ~$2-4 per run

**Steps:**
```bash
# 1. Setup Modal
python3 -m modal setup

# 2. Login to Hugging Face
pip3 install huggingface-hub
huggingface-cli login

# 3. Upload data to Modal (if using Modal config)
# The config needs to be updated to use Modal volume

# 4. Start training
cd leap-finetune
pip3 install -e .
leap-finetune ../configs/electrocom_multitask_modal.yaml
```

**Note:** The Modal config currently points to `/electrocom-vlm/` paths. You'll need to either:
- Upload your data to Modal volume, OR
- Update the config to use local paths and run on Modal with local data

### Option 2: Local GPU Training (If you have CUDA GPU with 16GB+ VRAM)

**Pros:**
- No cloud costs
- Full control
- Can iterate quickly

**Cons:**
- Requires powerful GPU (16GB+ VRAM)
- Slower than H100
- Training time: 4-6 hours

**Steps:**
```bash
# 1. Install PyTorch with CUDA
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Install transformers and other dependencies
pip3 install transformers accelerate peft bitsandbytes

# 3. Login to Hugging Face
huggingface-cli login

# 4. Install leap-finetune
cd leap-finetune
pip3 install -e .

# 5. Start training
leap-finetune ../configs/electrocom_local.yaml
```

### Option 3: CPU/Small GPU Training (For Testing Only)

**Pros:**
- Works on any machine
- Good for testing the pipeline

**Cons:**
- VERY slow (days to weeks)
- Not recommended for production
- Limited model quality

**Steps:**
```bash
# 1. Install PyTorch (CPU version)
pip3 install torch torchvision

# 2. Install dependencies
pip3 install transformers accelerate peft

# 3. Login to Hugging Face
huggingface-cli login

# 4. Install leap-finetune
cd leap-finetune
pip3 install -e .

# 5. Start training (will be VERY slow)
leap-finetune ../configs/electrocom_local_cpu.yaml
```

## Recommended Approach: Modal Cloud Training

Since you're on macOS without a powerful NVIDIA GPU, **Modal is the best option**. Here's the complete workflow:

### Step 1: Setup Modal
```bash
# Install Modal
pip3 install modal

# Setup Modal account (follow prompts)
python3 -m modal setup
```

### Step 2: Update Config for Local Data

Since our data is local, let's use a hybrid approach - run on Modal but with local data paths:

```bash
# Edit the config to use relative paths
# The leap-finetune will handle uploading data to Modal
```

### Step 3: Login to Hugging Face
```bash
pip3 install huggingface-hub
huggingface-cli login
```
You'll need to:
1. Create account at https://huggingface.co
2. Accept the LFM2.5-VL-450M model license
3. Create an access token
4. Paste the token when prompted

### Step 4: Install leap-finetune
```bash
cd leap-finetune
pip3 install -e .
cd ..
```

### Step 5: Start Training
```bash
cd leap-finetune

# For grounding-only (fastest, ~1 hour)
leap-finetune ../configs/electrocom_grounding_only.yaml

# OR for multi-task (best results, ~2 hours)
leap-finetune ../configs/electrocom_multitask_modal.yaml
```

## What Happens During Training

1. **Model Loading**: Downloads LFM2.5-VL-450M (~1.8 GB)
2. **Data Loading**: Loads your JSONL files
3. **LoRA Setup**: Adds trainable adapter layers
4. **Training Loop**: 
   - Processes images and text
   - Computes loss
   - Updates LoRA weights
   - Evaluates every N steps
5. **Checkpointing**: Saves best model based on metrics
6. **Completion**: Final model saved to outputs/

## Expected Training Metrics

### Grounding Task:
- **Loss**: Should decrease from ~2.0 to ~0.5
- **IoU@0.5**: Should reach 0.5-0.7
- **Training time**: ~1-2 hours on H100

### VQA Task:
- **Loss**: Should decrease from ~1.5 to ~0.3
- **Accuracy**: Should reach 70-85%
- **Training time**: ~30-45 minutes on H100

### Caption Task:
- **Loss**: Should decrease from ~1.8 to ~0.4
- **CIDEr**: Varies, higher is better
- **Training time**: ~30-45 minutes on H100

## After Training

### Download Model (if using Modal)
```bash
# List checkpoints
modal volume ls electrocom-vlm outputs/

# Download best checkpoint
modal volume get electrocom-vlm /electrocom-vlm/outputs/<run-name> ./outputs
```

### Test with llama.cpp
```bash
# Install llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
cd ..

# Convert and test
python3 test_model.py full ./outputs/<run-name> ElectroCom61/test/images/<image>.jpg
```

## Troubleshooting

### "No CUDA GPU available"
- Use Modal (Option 1) instead of local training
- Or use CPU config (very slow)

### "Out of memory"
- Reduce batch size in config
- Reduce image_size in config
- Use smaller LoRA rank

### "Model not found"
- Make sure you accepted the model license on Hugging Face
- Check your HF token has read permissions
- Try: `huggingface-cli whoami`

### "Modal authentication failed"
- Run: `modal token new`
- Follow the browser prompts

## Current Status

✅ Data prepared (4,977 samples)  
✅ Configs created  
✅ leap-finetune cloned  
⏳ Ready to start training!

## Next Command

**For Modal training (recommended):**
```bash
# Setup Modal first
python3 -m modal setup

# Then install and train
cd leap-finetune
pip3 install -e .
leap-finetune ../configs/electrocom_grounding_only.yaml
```

**For local GPU training:**
```bash
# Install dependencies first
pip3 install torch torchvision transformers accelerate peft

# Then train
cd leap-finetune
pip3 install -e .
leap-finetune ../configs/electrocom_local.yaml
```

---

**Note:** Since you're on macOS, Modal is strongly recommended unless you have an Apple Silicon Mac with Metal support (which would require different setup).
