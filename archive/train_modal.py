"""
Modal training script for LFM2.5-VL-450M on ElectroCom61 dataset.
This script runs fine-tuning on Modal's H100 GPU.
"""
import modal
import os

# Create Modal app
app = modal.App("electrocom-vlm-finetune")

# Create/reference volume
volume = modal.Volume.from_name("electrocom-vlm", create_if_missing=True)

# Define the image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.2.1",
        "peft==0.13.2",
        "bitsandbytes==0.44.1",
        "datasets==3.1.0",
        "pillow==11.0.0",
        "tqdm==4.67.1",
        "wandb==0.18.7",
        "huggingface-hub==0.26.5",
    )
    .apt_install("unzip")
)

# Training function
@app.function(
    image=image,
    gpu="H100",
    timeout=7200,  # 2 hours
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train():
    """Fine-tune LFM2.5-VL-450M on ElectroCom61 dataset."""
    import subprocess
    import zipfile
    from pathlib import Path
    
    print("=" * 80)
    print("Starting ElectroCom61 VLM Fine-tuning on Modal H100")
    print("=" * 80)
    
    # Unzip images if not already done
    images_zip = Path("/data/electrocom61_images.zip")
    images_dir = Path("/data/ElectroCom61")
    
    if not images_dir.exists():
        print("\n📦 Extracting images...")
        with zipfile.ZipFile(images_zip, 'r') as zip_ref:
            zip_ref.extractall("/data")
        print("✓ Images extracted")
    else:
        print("✓ Images already extracted")
    
    # Update JSONL files to use correct image paths
    print("\n📝 Updating image paths in JSONL files...")
    import json
    
    for jsonl_file in [
        "/data/electrocom_grounding_train.jsonl",
        "/data/electrocom_grounding_eval.jsonl",
        "/data/electrocom_vqa_train.jsonl",
        "/data/electrocom_vqa_eval.jsonl",
        "/data/electrocom_caption_train.jsonl",
        "/data/electrocom_caption_eval.jsonl",
    ]:
        # Read and update paths
        updated_lines = []
        with open(jsonl_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                # Update image path to absolute path in Modal
                data['image'] = f"/data/{data['image']}"
                updated_lines.append(json.dumps(data) + '\n')
        
        # Write back
        with open(jsonl_file, 'w') as f:
            f.writelines(updated_lines)
    
    print("✓ Image paths updated")
    
    # Create training script
    print("\n🚀 Starting fine-tuning...")
    
    training_script = """
import torch
from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from PIL import Image
import json

print("Loading model and processor...")
model_name = "LiquidAI/LFM2.5-VL-450M"
processor = AutoProcessor.from_pretrained(model_name)
model = AutoModelForVision2Seq.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print("Setting up LoRA...")
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("Loading dataset...")
def load_jsonl_dataset(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

train_data = load_jsonl_dataset("/data/electrocom_grounding_train.jsonl")
eval_data = load_jsonl_dataset("/data/electrocom_grounding_eval.jsonl")[:50]  # Limit eval for speed

print(f"Loaded {len(train_data)} training samples and {len(eval_data)} eval samples")

def preprocess_function(examples):
    images = [Image.open(ex['image']).convert('RGB') for ex in examples]
    texts = [ex['conversations'][0]['value'] for ex in examples]
    labels = [ex['conversations'][1]['value'] for ex in examples]
    
    # Process inputs
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048
    )
    
    # Process labels
    label_inputs = processor(
        text=labels,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    
    inputs["labels"] = label_inputs["input_ids"]
    return inputs

print("Setting up training arguments...")
training_args = TrainingArguments(
    output_dir="/data/outputs",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    bf16=True,
    dataloader_num_workers=4,
    remove_unused_columns=False,
    report_to="none",
)

print("Creating trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=lambda x: preprocess_function(x),
)

print("\\n" + "="*80)
print("Starting training...")
print("="*80 + "\\n")

trainer.train()

print("\\n" + "="*80)
print("Training complete! Saving model...")
print("="*80 + "\\n")

trainer.save_model("/data/outputs/final_model")
processor.save_pretrained("/data/outputs/final_model")

print("✓ Model saved to /data/outputs/final_model")
"""
    
    # Write and run training script
    with open("/tmp/train.py", "w") as f:
        f.write(training_script)
    
    # Run training
    result = subprocess.run(
        ["python3", "/tmp/train.py"],
        capture_output=False,
        text=True
    )
    
    if result.returncode == 0:
        print("\n" + "=" * 80)
        print("✓ Training completed successfully!")
        print("=" * 80)
        print("\nTo download your model:")
        print("  modal volume get electrocom-vlm /data/outputs/final_model ./my_finetuned_model")
    else:
        print("\n✗ Training failed!")
        raise Exception("Training failed")
    
    # Commit volume changes
    volume.commit()


@app.local_entrypoint()
def main():
    """Entry point for running the training."""
    train.remote()


if __name__ == "__main__":
    main()
