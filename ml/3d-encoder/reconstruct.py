"""Convert VGGT world points and camera poses to a calibrated Z-up frame."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def calibration(up, scale):
    z = np.asarray(up, dtype=float)
    if (
        z.shape != (3,)
        or not np.isfinite(z).all()
        or not np.linalg.norm(z)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Supply a nonzero up vector and positive metres per unit")
    z = z / np.linalg.norm(z)
    x = np.eye(3)[np.argmin(abs(z))]
    x = x - x.dot(z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def frames(source, temp, limit):
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(paths) < 2:
            raise ValueError("At least two views required")
        return [
            str(paths[i]) for i in np.linspace(0, len(paths) - 1, min(limit, len(paths)), dtype=int)
        ]
    import cv2

    capture = cv2.VideoCapture(str(source))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 2:
            raise ValueError("Unreadable or short clip")
        paths = []
        for index in np.linspace(0, count - 1, min(limit, count), dtype=int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = capture.read()
            path = temp / f"{index}.png"
            if not ok or not cv2.imwrite(str(path), image):
                raise ValueError(f"Cannot extract frame {index}")
            paths.append(str(path))
        return paths
    finally:
        capture.release()


def reconstruct(args):
    import torch

    sys.path.insert(0, str(args.repository.resolve(strict=True)))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    rotation = calibration(args.up, args.scale)
    if args.views < 2:
        raise ValueError("At least two views required")
    with TemporaryDirectory() as folder:
        paths = frames(args.source, Path(folder), args.views)
        images = load_and_preprocess_images(paths)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VGGT.from_pretrained(args.checkpoint).eval().requires_grad_(False).to(device)
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        images = images[None].to(device)
        tokens, start = model.aggregator(images)
        with torch.autocast(device, enabled=False):
            pose = model.camera_head(tokens)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, images.shape[-2:])
            points, confidence = model.point_head(tokens, images=images, patch_start_idx=start)

    def array(tensor):
        return tensor[0].float().cpu().numpy()

    xyz = array(points) @ rotation.T * args.scale
    conf = array(confidence)
    mask = np.isfinite(xyz).all(-1) & np.isfinite(conf) & (conf >= args.confidence)
    if not mask.any():
        raise ValueError("No points above confidence threshold")
    rgb = np.rint(array(images).transpose(0, 2, 3, 1) * 255).clip(0, 255)
    camera = array(extrinsic)
    camera[:, :, :3] = camera[:, :, :3] @ rotation.T
    camera[:, :, 3] *= args.scale
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "cameras.npz",
        world_to_camera=camera,
        intrinsic=array(intrinsic),
        frames=[Path(p).name for p in paths],
        height=images.shape[-2],
        width=images.shape[-1],
    )
    from PIL import Image

    for i, frame in enumerate(rgb):
        Image.fromarray(frame.astype(np.uint8)).save(args.output / f"frame_{i}.png")
    if args.tokens:
        torch.save(
            {"patches": tokens[-1][:, :, start:].cpu(), "pose": pose.cpu()},
            args.output / "geometry.pt",
        )
    header = f"ply\nformat ascii 1.0\nelement vertex {mask.sum()}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header"
    np.savetxt(
        args.output / "point_cloud.ply",
        np.column_stack((xyz[mask], rgb[mask])),
        fmt="%.6f %.6f %.6f %d %d %d",
        header=header,
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repository", type=Path, default=Path("refs/vggt"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--up", type=float, nargs=3, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=1.5)
    parser.add_argument("--tokens", action="store_true")
    reconstruct(parser.parse_args())
