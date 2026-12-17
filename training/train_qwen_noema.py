#!/usr/bin/env python3
"""
NOEMA SFT + GRPO (RLVR) Training Recipe for Qwen Models
=======================================================
Trains a Qwen model to think and emit mathematically SAT-proved bare-metal NOEMA Token IR
(`<nma>...</nma>`) directly from Boundary Contracts (`.nmac`) using NOEMA's built-in
64-bit CDCL SAT prover + native x86-64/ARM64/Wasm codegen as the verifiable RL reward!

Two built-in hardware profiles:
  1. `--profile local-12gb`  : QLoRA SFT + GRPO on `Qwen/Qwen2.5-Coder-3B-Instruct`
                               (fits on a single 12 GB NVIDIA RTX 4070 Ti!)
  2. `--profile qwen4-35b`   : LoRA/QLoRA SFT + GRPO on `Qwen/Qwen4-35B-A3B`
                               (for 1x 80 GB A100 / H100 cloud GPU!)

Quick start (zero-dependency dry run — verifies dataset gen + RLVR SAT scorer live):
    PYTHONPATH=python python training/train_qwen_noema.py --dry-run

Full SFT + GRPO training (requires `pip install torch transformers peft trl datasets bitsandbytes`):
    PYTHONPATH=python python training/train_qwen_noema.py --profile local-12gb --stage sft --count 10000
    PYTHONPATH=python python training/train_qwen_noema.py --profile local-12gb --stage grpo --adapter out/noema-sft
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from noema.rlvr import NoemaRlvrScorer, generate_dataset  # noqa: E402

PROFILES = {
    "local-12gb": {
        "model_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "load_in_4bit": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 768,
        "grpo_num_generations": 4,
        "lr_sft": 2e-4,
        "lr_grpo": 5e-6,
    },
    "qwen4-35b": {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "load_in_4bit": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 1024,
        "grpo_num_generations": 8,
        "lr_sft": 1e-4,
        "lr_grpo": 3e-6,
    },
}


def run_dry_run(dataset_path: Path, count: int) -> None:
    print(f"[NOEMA RLVR Dry-Run] Generating {count} SAT-verified examples -> {dataset_path}")
    out = generate_dataset(str(dataset_path), count=count)
    print(out.strip())

    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sample_n = min(len(rows), 250)
    contracts = [r["contract"] for r in rows[:sample_n]]
    candidates = [f"<nma>{r['target_ir']}</nma>" for r in rows[:sample_n]]

    t0 = time.perf_counter()
    with NoemaRlvrScorer() as scorer:
        scores = scorer.score_batch(contracts, candidates)
    dt = time.perf_counter() - t0

    proved = sum(1 for s in scores if s["sat_proved"])
    avg_r = sum(s["total_reward"] for s in scores) / max(len(scores), 1)
    print(
        f"[NOEMA RLVR Scorer] Verified {sample_n} rollouts in {dt * 1000:.1f} ms "
        f"({sample_n / max(dt, 1e-6):.0f} rollouts/sec) | "
        f"SAT-proved={proved}/{sample_n} ({100.0 * proved / sample_n:.1f}%) | "
        f"Avg reward={avg_r:.3f}"
    )


def run_sft(args: argparse.Namespace, cfg: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(generate_dataset(str(dataset_path), count=args.count))

    model_id = args.model or cfg["model_id"]
    print(f"[NOEMA SFT] Loading {model_id} (4-bit={cfg['load_in_4bit']})...")

    bnb = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if cfg["load_in_4bit"]
        else None
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=str(dataset_path), split="train")
    sft_cfg = SFTConfig(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr_sft"],
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        max_length=cfg["max_seq_len"],
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        args=sft_cfg,
    )
    trainer.train()
    trainer.save_model(args.out_dir)
    print(f"[NOEMA SFT] Saved LoRA adapter to {args.out_dir}")


def run_grpo(args: argparse.Namespace, cfg: dict) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(generate_dataset(str(dataset_path), count=args.count))

    model_id = args.model or cfg["model_id"]
    print(f"[NOEMA GRPO-RLVR] Loading {model_id} (adapter={args.adapter})...")

    bnb = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if cfg["load_in_4bit"]
        else None
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    peft_cfg = None
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )

    raw_ds = load_dataset("json", data_files=str(dataset_path), split="train")
    # GRPO expects `prompt` (system + user messages) plus `contract` column for NOEMA reward!
    grpo_ds = raw_ds.map(lambda r: {"prompt": r["messages"][:2], "contract": r["contract"]})

    grpo_cfg = GRPOConfig(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=cfg["grad_accum"],
        num_generations=cfg["grpo_num_generations"],
        max_completion_length=256,
        learning_rate=cfg["lr_grpo"],
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
    )

    with NoemaRlvrScorer() as scorer:
        trainer = GRPOTrainer(
            model=model,
            processing_class=tok,
            reward_funcs=[scorer.grpo_reward_fn],
            args=grpo_cfg,
            train_dataset=grpo_ds,
            peft_config=peft_cfg,
        )
        trainer.train()
        trainer.save_model(args.out_dir)
    print(f"[NOEMA GRPO-RLVR] Saved RLVR-trained adapter to {args.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Qwen models natively on NOEMA with SAT+Hardware RLVR")
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="local-12gb")
    ap.add_argument("--model", type=str, default=None, help="Override HuggingFace model ID")
    ap.add_argument("--stage", choices=["sft", "grpo"], default="sft")
    ap.add_argument("--dataset", type=str, default="artifacts/noema_sft.jsonl")
    ap.add_argument("--count", type=int, default=5000, help="Verified examples to synthesize if dataset missing")
    ap.add_argument("--adapter", type=str, default=None, help="Starting SFT LoRA adapter path for GRPO")
    ap.add_argument("--out-dir", type=str, default="artifacts/qwen_noema_lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="Run zero-dep dataset gen + RLVR scorer benchmark only")
    args = ap.parse_args()

    cfg = PROFILES[args.profile]
    if args.dry_run:
        run_dry_run(Path(args.dataset), args.count)
    elif args.stage == "sft":
        run_sft(args, cfg)
    else:
        run_grpo(args, cfg)


if __name__ == "__main__":
    main()
