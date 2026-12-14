"""Run with the isolated torch environment."""

import torch
from fusion import GeometryProjector


def main():
    torch.manual_seed(12)
    net = GeometryProjector(16, 9, 24, visual_dim=8, width=32, slots=4, heads=4)
    patches = torch.randn(2, 3, 6, 16)
    pose = torch.randn(2, 3, 9)
    visual = torch.randn(2, 3, 5, 8)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    out = net(patches, pose, visual, valid)
    assert out.shape == (2, 4, 24)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    patches[0, 2] += 500
    pose[0, 2] -= 300
    torch.testing.assert_close(net(patches, pose, visual, valid)[0], out[0])
    print("Fusion shapes, gradients and view masking passed")


if __name__ == "__main__":
    main()
