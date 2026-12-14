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
