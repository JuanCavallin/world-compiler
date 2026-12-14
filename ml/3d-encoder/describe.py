"""Generate constrained semantic proposals with a local Qwen2.5-VL checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(args.checkpoint, torch_dtype="auto")
        .eval()
        .to("cuda" if torch.cuda.is_available() else "cpu")
    )
    scene = (args.folder / "scene.sdsl").read_text(encoding="utf8")
    proposals = {}
    for path in sorted(args.folder.glob("*.png")):
        prompt = f"""Inspect the crop for {path.stem} in this level:
{scene}
Return one JSON object only. Optional keys are class, mat, style (strings), tags (array of identifier strings), rel (a string such as next_to:other_id or on_top_of:floor), gameplay (object with kind spawn or trigger plus event for triggers). Only include supported observations. Use an empty object if unsure."""
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        with Image.open(path) as image, torch.inference_mode():
            inputs = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(
                model.device
            )
            result = model.generate(**inputs, max_new_tokens=200, do_sample=False)
            decoded = processor.decode(
                result[0, inputs.input_ids.size(1) :], skip_special_tokens=True
            )
            proposals[path.stem] = json.loads(decoded)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(proposals, stream, indent=2)


if __name__ == "__main__":
    main()
