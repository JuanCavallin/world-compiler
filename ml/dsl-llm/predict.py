"""Generate authoring and repair candidates from an ordered stack of LoRA adapters."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", action="append", default=[])
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    for adapter in args.adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        if hasattr(model, "peft_config"):
            del model.peft_config
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    for task in sorted(args.tasks.glob("*.txt")):
        chat = [{"role": "user", "content": task.read_text(encoding="utf8")}]
        ids = tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=args.limit,
                do_sample=False,
            )
        text = tokenizer.decode(outputs[0, ids.size(1) :], skip_special_tokens=True)
        (args.output / task.with_suffix(".sdsl").name).write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
