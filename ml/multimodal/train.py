"""Train a prefix projector on verified paired feature and DSL shards."""

import argparse
from pathlib import Path

import torch
from fusion import GeometryProjector, supervised_loss
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    return data["patches"].float(), data["pose"].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--tune-backbone", action="store_true")
    parser.add_argument(
        "--predict", type=Path, help="Use trained projector and write candidate scenes"
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    torch.manual_seed(42)
    files = sorted(args.root.rglob("geometry.pt"))
    if not files or args.epochs < 1:
        parser.error("Need geometry.pt shards and at least one epoch")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.predict and args.tune_backbone:
        parser.error("Choose prediction or training")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32 if args.tune_backbone or device == "cpu" else "auto"
    ).to(device)
    model.requires_grad_(args.tune_backbone).train(args.tune_backbone)
    if args.tune_backbone:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    first, pose = load(files[0], device)
    projector = GeometryProjector(
        first.size(-1), pose.size(-1), model.get_input_embeddings().weight.size(-1)
    ).to(device)
    args.output.mkdir(parents=True)
    prompt = tokenizer("Write Scene DSL v0.1 for these views.\n", return_tensors="pt").input_ids.to(
        device
    )
    if args.predict:
        projector.load_state_dict(torch.load(args.predict, map_location=device, weights_only=True))
        projector.eval()
        model.eval()
        with torch.no_grad():
            for path in files:
                patches, pose = load(path, device)
                tokens = model.get_input_embeddings()(prompt)
                prefix = projector(patches, pose).to(tokens)
                inputs = torch.cat((prefix, tokens), dim=1)
                prediction = model.generate(
                    inputs_embeds=inputs,
                    attention_mask=torch.ones(
                        inputs.shape[:2], dtype=torch.long, device=inputs.device
                    ),
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    do_sample=False,
                )
                destination = args.output / path.parent.relative_to(args.root) / "ground_truth.sdsl"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(
                    tokenizer.decode(prediction[0], skip_special_tokens=True), encoding="utf8"
                )
        return
    params = list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=args.learning_rate or (1e-5 if args.tune_backbone else 1e-4), foreach=False
    )
    for _ in range(args.epochs):
        for path in files:
            text = path.with_name("ground_truth.sdsl").read_text(encoding="utf8")
            answer = tokenizer(
                text + tokenizer.eos_token, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(device)
            ids = torch.cat((prompt, answer), dim=1)
            labels = ids.clone()
            labels[:, : prompt.size(1)] = -100
            patches, pose = load(path, device)
            optimizer.zero_grad()
            loss = supervised_loss(model, projector, patches, pose, ids, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            print(path.parent.name, loss.item(), flush=True)
    torch.save(projector.state_dict(), args.output / "projector.pt")
    if args.tune_backbone:
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
