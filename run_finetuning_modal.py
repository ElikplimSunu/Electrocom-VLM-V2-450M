"""
Run ElectroCom61 fine-tuning on Modal using leap-finetune.
This script handles the Modal setup and runs leap-finetune in the cloud.
"""
import modal

app = modal.App("electrocom-finetune")

# Create image with leap-finetune
image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).apt_install(
    "git"
).pip_install(
    "uv",
    "Pillow"  # Required for image loading/validation
).run_commands(
    "git clone https://github.com/Liquid4All/leap-finetune /leap-finetune",
    "cd /leap-finetune && uv sync"
)

volume = modal.Volume.from_name("electrocom-vlm", create_if_missing=True)

@app.function(
    image=image,
    timeout=600,
    volumes={"/data": volume},
)
def setup_volume():
    """Extract images to volume (one-time setup)."""
    import zipfile
    from pathlib import Path
    
    images_zip = Path("/data/electrocom61_images.zip")
    images_dir = Path("/data/ElectroCom61")
    
    if images_zip.exists() and not images_dir.exists():
        print("📦 Extracting images to volume...")
        with zipfile.ZipFile(images_zip, 'r') as zip_ref:
            zip_ref.extractall("/data")
        print(f"✓ Extracted {len(list(images_dir.rglob('*.jpg')))} images")
        volume.commit()
        print("✓ Volume committed")
        return "Images extracted and committed"
    elif images_dir.exists():
        return f"Images already exist ({len(list(images_dir.rglob('*.jpg')))} files)"
    else:
        return "Error: zip file not found"

@app.function(
    image=image,
    timeout=600,
    volumes={"/data": volume},
)
def upload_jsonl_files(train_content: str, eval_content: str):
    """Upload JSONL files to volume."""
    from pathlib import Path
    
    train_jsonl = Path("/data/leap_electrocom_grounding_train.jsonl")
    eval_jsonl = Path("/data/leap_electrocom_grounding_eval.jsonl")
    
    print("📝 Writing JSONL files to volume...")
    
    # Write training JSONL
    with open(train_jsonl, 'w') as f:
        f.write(train_content)
    print(f"✓ Wrote training JSONL ({len(train_content)} bytes)")
    
    # Write eval JSONL
    with open(eval_jsonl, 'w') as f:
        f.write(eval_content)
    print(f"✓ Wrote eval JSONL ({len(eval_content)} bytes)")
    
    # Commit to volume
    volume.commit()
    print("✓ JSONL files committed to volume")
    
    return "JSONL files uploaded"

@app.function(
    image=image,
    gpu="H100",
    timeout=10800,  # 3 hours
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def finetune():
    """Run fine-tuning with leap-finetune."""
    import subprocess
    import os
    from pathlib import Path
    
    # Reload volume to get latest files
    volume.reload()
    
    print("=" * 80)
    print("ElectroCom61 VLM Fine-tuning with leap-finetune on Modal H100")
    print("=" * 80)
    
    # Verify images exist
    images_dir = Path("/data/ElectroCom61")
    if not images_dir.exists():
        raise Exception("Images not found! Run setup_volume() first.")
    
    num_images = len(list(images_dir.rglob('*.jpg')))
    print(f"✓ Found {num_images} images in volume")
    
    # Verify JSONL files exist
    train_jsonl = Path("/data/leap_electrocom_grounding_train.jsonl")
    eval_jsonl = Path("/data/leap_electrocom_grounding_eval.jsonl")
    
    if not train_jsonl.exists():
        raise Exception("Training JSONL not found!")
    if not eval_jsonl.exists():
        raise Exception("Eval JSONL not found!")
    
    print(f"✓ Training data: {train_jsonl}")
    print(f"✓ Eval data: {eval_jsonl}")
    
    # Update config to use correct volume paths
    config_content = """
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
"""
    
    with open("/tmp/config.yaml", "w") as f:
        f.write(config_content)
    
    print("\n🚀 Starting leap-finetune...")
    print("=" * 80)
    
    # Run leap-finetune
    result = subprocess.run(
        ["/leap-finetune/.venv/bin/leap-finetune", "/tmp/config.yaml"],
        cwd="/data",  # Run from /data so absolute paths with /data/ prefix work
        env={
            **os.environ,
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            "RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE": "1"  # Allow Ray to use slower storage
        },
        capture_output=False
    )
    
    if result.returncode == 0:
        print("\n" + "=" * 80)
        print("✓ Training completed successfully!")
        print("=" * 80)
        print("\nTo download your model:")
        print("  modal volume get electrocom-vlm /data/outputs ./my_finetuned_model")
    else:
        print("\n✗ Training failed!")
        raise Exception("Training failed")
    
    volume.commit()

@app.local_entrypoint()
def main():
    """Entry point."""
    from pathlib import Path
    
    # First, setup the volume with images
    print("Setting up volume...")
    result = setup_volume.remote()
    print(result)
    
    # Upload JSONL files
    print("\nUploading JSONL files...")
    train_jsonl_path = Path("data/leap_electrocom_grounding_train.jsonl")
    eval_jsonl_path = Path("data/leap_electrocom_grounding_eval.jsonl")
    
    if not train_jsonl_path.exists() or not eval_jsonl_path.exists():
        raise Exception("JSONL files not found locally!")
    
    train_content = train_jsonl_path.read_text()
    eval_content = eval_jsonl_path.read_text()
    
    result = upload_jsonl_files.remote(train_content, eval_content)
    print(result)
    
    # Then run training
    print("\nStarting training...")
    finetune.remote()

if __name__ == "__main__":
    main()
