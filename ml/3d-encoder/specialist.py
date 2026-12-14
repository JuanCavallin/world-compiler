"""SpatialLM Qwen trainer and raw DSL generator. Use the upstream CUDA environment."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="ShareGPT JSONL for training or PLY for prediction"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--repository", type=Path, default=Path("refs/SpatialLM"))
    parser.add_argument("--model", default="manycore-research/SpatialLM1.1-Qwen-0.5B")
    parser.add_argument("--mode", choices=("lora", "full", "predict"), default="lora")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Expected unused output and positive epoch count")
    sys.path.insert(0, str(args.repository.resolve(strict=True)))
    from inference import preprocess_point_cloud
    from spatiallm import Layout
    from spatiallm.pcd import get_points_and_colors, load_o3d_pcd

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    model.set_point_backbone_dtype(torch.float32)
    bins = model.config.point_config["num_bins"]

    def features(path):
        xyz, rgb = get_points_and_colors(load_o3d_pcd(str(path)))
        return preprocess_point_cloud(xyz, rgb, Layout.get_grid_size(bins), bins).cuda()

    def prompt(text):
        text = text.replace("<point_cloud>", "<|point_start|><|point_pad|><|point_end|>")
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt"
        ).cuda()

    if args.mode == "predict":
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter))
        model.eval()
        ids = prompt("<point_cloud>Write Scene DSL v0.1 for this level.")
        with torch.no_grad():
            result = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                point_clouds=features(args.source),
                do_sample=False,
                max_new_tokens=4096,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            tokenizer.decode(result[0, ids.size(1) :], skip_special_tokens=True), encoding="utf8"
        )
        return
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]
            ),
        )
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)
    for _ in range(args.epochs):
        with args.source.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                user, answer = row["conversations"]
                prefix = prompt(user["value"])
                target = tokenizer(
                    answer["value"] + tokenizer.eos_token,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).input_ids.cuda()
                ids = torch.cat((prefix, target), dim=1)
                labels = ids.clone()
                labels[:, : prefix.size(1)] = -100
                cloud = features(args.source.parent / row["point_clouds"][0])
                optimizer.zero_grad()
                loss = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    point_clouds=cloud,
                    labels=labels,
                    use_cache=False,
                ).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
                optimizer.step()
                print(loss.item())
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
