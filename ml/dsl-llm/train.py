"""Fit a causal text backbone to oracle JSONL with LoRA."""

import argparse
from math import gcd
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "dpo"))
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint directory")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto" if torch.cuda.is_available() else torch.float32
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
        # PEFT leaves stale adapter metadata on the merged base in 0.15.
        if hasattr(model, "peft_config"):
            del model.peft_config
    data = load_dataset("json", data_files=str(args.data), split="train")
    common = {
        "output_dir": str(args.output),
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": gcd(len(data), 4),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 1e-5,
        "report_to": "none",
    }
    adapter = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    if args.stage == "dpo":
        config = DPOConfig(**common, max_length=8192, max_prompt_length=5120)
        trainer = DPOTrainer(
            model=model,
            args=config,
            processing_class=tokenizer,
            train_dataset=data,
            peft_config=adapter,
        )
    else:
        config = SFTConfig(**common, max_seq_length=8192)
        trainer = SFTTrainer(
            model=model,
            args=config,
            processing_class=tokenizer,
            train_dataset=data,
            peft_config=adapter,
        )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))


if __name__ == "__main__":
    main()
