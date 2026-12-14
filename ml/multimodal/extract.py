"""Cache frozen geometry for verified multi-view shards, one scene at a time."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open


def load_encoder(checkpoint, device):
    """Stream only the aggregation and pose parameters, keeping the camera in FP32."""
    from vggt.models.vggt import VGGT

    with init_empty_weights():
        model = VGGT(enable_depth=False, enable_point=False, enable_track=False)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        for key in model.state_dict():
            precision = dtype if key.startswith("aggregator.") else torch.float32
            set_module_tensor_to_device(
                model, key, device, value=weights.get_tensor(key), dtype=precision
            )
    return model.to(device).requires_grad_(False).eval(), dtype


@torch.inference_mode()
def extract(model, images, dtype):
    with torch.autocast(images.device.type, dtype=dtype, enabled=dtype != torch.float32):
        layers, start = model.aggregator(images)
    tokens = layers[-1]
    pose = model.camera_head([tokens[:, :, :1].float()])[-1]
    patches = tokens[:, :, start:].contiguous()
    if not torch.isfinite(pose).all() or not torch.isfinite(patches).all():
        raise ValueError("Nonfinite features")
    return {"patches": patches.cpu(), "pose": pose.cpu()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path("refs/vggt"))
    parser.add_argument("--views", type=int, default=3)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve(strict=True)))
    from vggt.utils.load_fn import load_and_preprocess_images

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, dtype = load_encoder(args.checkpoint, device)
    args.output.mkdir(parents=True, exist_ok=True)
    for source in args.source:
        target = args.output / source.name
        paths = sorted((source / "multi_view_rgb").glob("*.png"))[: args.views]
        if len(paths) < 2 or args.views < 2 or target.exists():
            raise ValueError(f"Need multiple RGB views and unused destination for {source}")
        images = load_and_preprocess_images([str(p) for p in paths])[None].to(device)
        result = extract(model, images, dtype)
        result["views"] = [p.name for p in paths]
        with TemporaryDirectory(dir=args.output) as folder:
            stage = Path(folder) / "shard"
            stage.mkdir()
            torch.save(result, stage / "geometry.pt")
            truth = source / "ground_truth.sdsl"
            if truth.exists():
                (stage / truth.name).write_bytes(truth.read_bytes())
            stage.rename(target)
        print(target, tuple(result["patches"].shape), tuple(result["pose"].shape), flush=True)


if __name__ == "__main__":
    main()
