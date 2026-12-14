# Geometry prefix experiments

Use the frozen VGGT extractor in [3d-encoder](../3d-encoder/README.md)
with `--tokens` on a shard's multi_view_rgb directory. Keep the resulting
`geometry.pt` beside the verified `ground_truth.sdsl` in a separate tree.
Hold out test levels before training. Use the same checkpoint and preprocessing
across splits. One feature file represents one scene.

```powershell
uv run --project ml/multimodal ml/multimodal/check_fusion.py
uv run --project ml/multimodal ml/multimodal/train.py checkpoints/base data/train checkpoints/projector
uv run --project ml/multimodal ml/multimodal/train.py checkpoints/base data/test artifacts/predictions --predict checkpoints/projector/projector.pt
uv run python -m sdsl_eval.benchmark data/test artifacts/predictions artifacts/scores
```

The runner uses a causal decoder with VGGT patch and camera features.
The projector also accepts an optional parallel stream of RGB embeddings.
Object queries attend across views, then self-attention mixes the resulting
slots before projection. Use `--tune-backbone` to update the decoder too.
In that case supply the saved model directory as the model during prediction.
Raw generations are candidates. The benchmark checks the candidates before
scoring them. See [local experiment notes](../../docs/EXPERIMENTS.md) for the tested setup and limitations.

## Extracting features on a single GPU

For a local VGGT 1B checkpoint in safetensors format, the following commands
load only the aggregator and camera head. The aggregator uses BF16 on capable
CUDA devices and the camera head runs in FP32. The CLI picks the first three
RGB views in filename order and records their names with the tensors.

```powershell
uv run --project ml/multimodal ml/multimodal/extract.py checkpoints/vggt data/courses/course_0 data/courses/course_1 --output data/train
uv run --project ml/multimodal ml/multimodal/extract.py checkpoints/vggt data/courses/course_2 --output data/test
```

Each source directory must have a multi_view_rgb subdirectory. The extractor
copies ground_truth.sdsl when present. Only use verified ground truth for
training. Set `--views` to change the view count. Use the same split and
view order when comparing checkpoints. Use `--export` on the benchmark to
keep verified Blender scripts, Rojo models and OpenUSD stages.
