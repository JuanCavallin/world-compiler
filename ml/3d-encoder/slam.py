"""Run MASt3R-SLAM and convert its world coordinates and trajectory to metric Z-up."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData
from reconstruct import calibration
from scipy.spatial.transform import Rotation


def convert(folder, output, up, scale):
    rotation = calibration(up, scale)
    (source,) = folder.glob("*.ply")
    cloud = PlyData.read(source, mmap=False)
    vertices = cloud["vertex"].data
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    points = xyz @ rotation.T * scale
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("No valid SLAM geometry")
    for axis, column in zip("xyz", points.T, strict=True):
        vertices[axis] = column
    trajectory = np.loadtxt(source.with_suffix(".txt"), ndmin=2)
    if trajectory.shape[1] != 8 or not np.isfinite(trajectory).all():
        raise ValueError("Expected timestamp, position and xyzw quaternion")
    world_to_camera = (
        Rotation.from_quat(trajectory[:, 4:]).as_matrix().transpose(0, 2, 1) @ rotation.T
    )
    centers = trajectory[:, 1:4] @ rotation.T * scale
    translation = -world_to_camera @ centers[:, :, None]
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "cameras.npz",
        timestamps=trajectory[:, 0],
        world_to_camera=np.concatenate((world_to_camera, translation), axis=2),
    )
    cloud.write(str(output / "point_cloud.ply"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repository", type=Path, default=Path("refs/MASt3R-SLAM"))
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--up", type=float, nargs=3, required=True)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        subprocess.run(
            [
                str(args.python.absolute()),
                "main.py",
                "--dataset",
                str(args.source.resolve(strict=True)),
                "--no-viz",
                "--save-as",
                temp,
            ],
            cwd=args.repository,
            check=True,
            timeout=7200,
        )
        convert(Path(temp), args.output, args.up, args.scale)
