# Point cloud baseline

Use Python 3.11 or 3.12 in this separate uv project. Point the repository
option at a local VGGT checkout. Supply a compatible Hugging Face checkpoint
or local directory whose license permits the intended use.

```powershell
uv run --project ml/3d-encoder ml/3d-encoder/reconstruct.py frames data/reconstruction --checkpoint checkpoints/vggt --up 0 -1 0 --scale 1.4 --tokens
uv run python -m sdsl_ingest.spatial data/reconstruction/point_cloud.ply artifacts/reconstruction.sdsl --python refs/SpatialLM/.venv/Scripts/python.exe
```

The example calibration is illustrative. VGGT coordinates need a measured
up direction and a known distance divided by its predicted length to recover
metres. Calibrate separately for each reconstruction. Camera matrices map
Z-up metres into OpenCV camera coordinates. Intrinsics correspond to the
preprocessed images. The optional token file stores final patch features
and native pose encodings before calibration.

For the second step install SpatialLM and its compiled CUDA extensions
using the upstream checkout's instructions in its own environment. Use
`--repository` to select that checkout. Alternatively pass the metric text
output of its inference script instead of the PLY and omit `--python`.
Door and window boxes annotate their parent walls without cutting openings.
The adapter moves overlapping props in 5 cm steps, failing on unresolved
collisions. It verifies both exchange formats before writing a draft.

CPU tests cover calibration, translation and collision repair. GPU inference
and the optional checkpoint downloads require separate integration testing.

## Specialist experiment

Run `uv run python -m sdsl_ingest.sharegpt data/courses data/sharegpt`
in the root workspace. It creates four synchronized quarter turns per synthetic
XYZ shard. Split the original scenes before augmentation to avoid leakage.
Only full-floor flat slabs can rotate without changing the DSL representation.

Run the following with the upstream SpatialLM Python environment, with PEFT
installed for LoRA. The custom loop consumes canonical DSL labels directly
because the stock training transform expects SpatialLM layout syntax.

```powershell
python ml/3d-encoder/specialist.py data/sharegpt/sharegpt.jsonl checkpoints/course --mode lora
python ml/3d-encoder/specialist.py data/reconstruction/point_cloud.ply artifacts/candidate.sdsl --mode predict --adapter checkpoints/course
uv run sdsl verify artifacts/candidate.sdsl
```

Use `--mode full` for a full fine-tune and `--model` for a full checkpoint.
Predictions are untrusted until verification succeeds. The upstream CUDA
training and inference loops have not been exercised locally.

## SLAM and semantic enrichment

`uv run --project ml/3d-encoder ml/3d-encoder/slam.py clip.mp4 data/slam --python refs/MASt3R-SLAM/.venv/Scripts/python.exe --up 0 -1 0 --scale 1`
delegates tracking to the upstream MASt3R-SLAM CUDA environment. Replace
the sample calibration with measured values. The output has metric world
points, timestamps and world-to-camera matrices. SLAM's trajectory file does
not include intrinsics. Use the VGGT path for the image crop workflow.

```powershell
uv run python -m sdsl_ingest.enrich artifacts/reconstruction.sdsl data/crops --frames data/reconstruction --offset 0 0 0
uv run --project ml/3d-encoder ml/3d-encoder/describe.py data/crops checkpoints/qwen-vl data/proposals.json
uv run python -m sdsl_ingest.enrich artifacts/reconstruction.sdsl artifacts/enriched.sdsl --predictions data/proposals.json
```

Use the translation printed by `sdsl_ingest.spatial`
as the `--offset`. Zero assumes aligned origins. Review the selected crops and
proposals before use. The largest projected area can be occluded. Only class,
material, style, tags, relations and optional gameplay annotations are accepted.
The final command verifies both engine targets. No model-generated code is run.

To turn aligned door and window annotations into holes, pass `--cut-openings`
to `sdsl_ingest.spatial`. This consumes the marker objects and emits v0.1
wall segments around each opening. The first segment keeps the original
wall ID. The converter rejects intersecting spans and openings outside the wall.
