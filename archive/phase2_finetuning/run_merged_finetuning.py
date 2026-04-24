import modal

app = modal.App("electrocom-merged-finetune")

# Create image with leap-finetune
image = modal.Image.from_registry(
    "nvidia/cuda:12.4.0-devel-ubuntu22.04",
    add_python="3.11"
).apt_install(
    "git"
).pip_install(
    "uv",
    "Pillow"
).run_commands(
    "git clone https://github.com/Liquid4All/leap-finetune /leap-finetune",
    "cd /leap-finetune && uv sync"
)

volume = modal.Volume.from_name("electrocom-vlm")

@app.function(
    image=image,
    gpu="H100",
    timeout=14400,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def finetune():
    """Run fine-tuning with full merged dataset."""
    import subprocess
    import os
    from pathlib import Path
    
    volume.reload()
    
    print("=" * 80)
    print("Phase 2: Full Merged Electronics Dataset Fine-tuning (Final Pass)")
    print("=" * 80)
    
    train_jsonl = Path("/data/merged_grounding_train.jsonl")
    eval_jsonl = Path("/data/data/leap_electrocom_grounding_eval.jsonl")
    
    # Final production config with fixes for Modal/DeepSpeed
    config_content = """
project_name: "electrocom-vlm-v2-final"
model_name: "LFM2.5-VL-450M"
training_type: "vlm_sft"

dataset:
  path: "/data/merged_grounding_train.jsonl"
  type: "vlm_sft"
  test_size: 0.02
  eval_path: "/data/data/leap_electrocom_grounding_eval.jsonl"

training_config:
  extends: "DEFAULT_VLM_SFT"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  per_device_eval_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 1.5e-4
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  weight_decay: 0.01
  max_grad_norm: 1.0
  optim: "adamw_torch"
  bf16: true
  logging_steps: 10
  eval_strategy: "steps"
  eval_steps: 150
  save_strategy: "steps"
  save_steps: 150
  save_total_limit: 1
  load_best_model_at_end: false # Fix: Prevents the 'checkpoint not found' error at the end
  dataloader_num_workers: 4
  output_dir: "/data/outputs/v2_final"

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
    
    config_path = "/tmp/final_config.yaml"
    with open(config_path, "w") as f:
        f.write(config_content)
    
    print("\n🚀 Starting full leap-finetune Phase 2 Final Pass...")
    
    result = subprocess.run(
        ["/leap-finetune/.venv/bin/leap-finetune", config_path],
        cwd="/data",
        env={
            **os.environ,
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            "RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE": "1"
        },
        capture_output=False
    )
    
    if result.returncode == 0:
        print("\n" + "=" * 80)
        print("✓ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nThe final merged model is located in the outputs/v2_final directory.")
    else:
        print("\n✗ Training failed!")
        raise Exception("Training failed")
    
    volume.commit()

@app.local_entrypoint()
def main():
    finetune.remote()
