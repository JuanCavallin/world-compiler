# Project TODO

Checked items track implementation. Local validation covered the CPU suite,
Blender and Rojo, a synthetic course, and a small SmolLM2 training run.
[Two-task benchmark results](../examples/benchmark/README.md) include both
failed retries. The editor bridges still need interactive tests. SLAM and
VGGT have conversion or calibration tests only. SpatialLM and Qwen-VL
inference require separate checkpoints and CUDA environments. The frozen
extractor uses VGGT. The projector passed a synthetic tensor gradient check
and a tiny decoder smoke run. Actual multi-view training is outstanding.
The v0.1 extension currently covers door and window cutouts. Additional
primitive types remain optional.

## Phase 0 — Frontier-LLM Vertical Slice MVP (Completed)

- [x] Clone reference repositories (`SpatialLM`, `scenescript`, `3DGraphLLM`, `MASt3R-SLAM`, `vggt`, `vggt-omega`) into `refs/` and install Rojo CLI binary for integration tests.
- [x] Initialize Tier 1 `uv` workspace in `pyproject.toml` (`packages/dsl-core`, `packages/compilers`, `packages/eval`, `apps/cli`, `apps/mcp-server`, excluding `ml/*`).
- [x] Implement `sdsl_core`: Pydantic v2 `SceneIR` models, `0.01 m` quantization, YAML + Lark parser (`parse_dsl`, `dump_dsl`, `DSLError`), 15-axis SAT 3D OBB collision checker (`find_collisions`), and zone/validation helpers (`workflow.py`).
- [x] Create `registry/assets.yaml` fallback catalog and bundle it into `sdsl_compilers` wheels via `hatch_build.py`.
- [x] Implement deterministic `openusd` (`.usda`, Z-up cm), `rojo` (`.model.json` / `.rbxmx`, Y-up studs), and standalone headless `blender` (`_runtime.py` canonical views + `rgb`/`som`/`depth`/`wireframe` probes) compilers plus `read_scene` transform reconstruction.
- [x] Implement `sdsl_eval` exact 3D OBB IoU (`obb_iou`), relation accuracy, collision count, and `_semantic_differences`.
- [x] Implement `sdsl` CLI (`validate`, `compile`, `verify`, `render`) and `sdsl-mcp` stdio server (`validate_dsl`, `compile_dsl`, `render_canonical_views`, `render_view`, `get_zone_dsl`).
- [x] Verify full test suite (`83 passed`), `ruff check` / `ruff format --check`, `sdsl verify examples/cyberpunk_alley_01.sdsl`, and `uv build --all-packages --offline`.
- [x] Optional Phase 0 polish: add a GitHub Actions workflow running Tier 1 CPU tests (`pytest -m "not blender"`), `ruff`, and wheel builds on every push.
- [x] Optional Phase 0 polish: record an example end-to-end MCP authoring transcript (natural-language prompt $\rightarrow$ 2–3 `validate_dsl` + `render_canonical_views` iterations $\rightarrow$ verified `.usda` + `.model.json`) in `examples/`.

---

## Phase 1 — Ingestion, Editor Bridges & Video-to-3D Front-End

### `packages/ingest/` (Engine Level Exporters)
- [x] Scaffold `packages/ingest/pyproject.toml` and add it to the Tier 1 `uv` workspace.
- [x] Build OpenUSD stage importer (`ingest_usd`) to convert arbitrary `.usda`/`.usdc` levels into `SceneIR` via OBB fitting and structural heuristics (`flat`, `wall`, `ramp`, `box`).
- [x] Build Blender scene exporter (`ingest_blender`) to extract world-space OBBs, material colors/roughness, and canonical reference renders from `.blend` scenes.
- [x] Build Roblox/Rojo importer (`ingest_rojo`) to convert arbitrary `.model.json` / `.rbxmx` hierarchies (parts, `SpawnLocation`, attributes, tags) into `SceneIR`.
- [x] Add round-trip & ingestion unit tests in `packages/eval/tests/test_ingest.py`.

### `packages/eval/` (Perceptual Verification)
- [x] Add optional image-space perceptual comparison (SSIM render diff) between reference level captures and recompiled Blender canonical renders.

### `plugins/` (Non-Python Engine Bridges)
- [x] Create `plugins/roblox-studio/`: Rojo `default.project.json` templates and a Luau Studio plugin for live export/import sync with `sdsl`.
- [x] Create `plugins/unreal-editor/`: Unreal Editor Python USD Stage bridge script to import `sdsl` `.usda` stages and export edited Unreal sublevels back to `packages/ingest/`.

### `ml/3d-encoder/` (Video-to-3D + Zero-Shot SpatialLM Baseline)
- [x] Create isolated `ml/3d-encoder/pyproject.toml` (outside root `uv` workspace) with PyTorch/CUDA dependencies.
- [x] Implement video-to-point-cloud adapter wrapping `MASt3R-SLAM` and `VGGT` / `VGGT-Omega` to emit Z-up metric point clouds (`.ply`) and camera poses from `.mp4` clips or image frames.
- [x] Wrap `SpatialLM1.1-Qwen-0.5B` inference to generate initial `Wall` / `Door` / `Window` / `Bbox` layout predictions from point clouds.
- [x] Implement `spatiallm_to_scene_ir()` translator mapping `SpatialLM` primitives into `SceneIR` + automated collision repair pass (`find_collisions`).
- [x] Add keyframe crop VLM pass to populate `class`, `mat`, `style`, `tags`, gameplay volumes, and `rel` edges.

---

## Phase 2 — 3D-Only Specialist Model (`ml/3d-encoder/`)

- [x] Build procedural game-world generator (multi-tier terrain, ramps, walls, props, `spawn`, `trigger`, `zone`, `rel`) gated by `parse_dsl` + `find_collisions`.
- [x] Build synthetic dataset export pipeline producing `(point_cloud.ply, multi_view_rgb, canonical_renders, ground_truth.sdsl)` shards (stored outside Git).
- [x] Extend `packages/eval` with terrain/ramp slope & elevation accuracy and gameplay-volume recall metrics.
- [x] Adapt `SpatialLM1.1-Qwen-0.5B` fine-tuning (`refs/SpatialLM/FINETUNE.md` ShareGPT format + Z-up yaw augmentation + LoRA/full-FT configs) to the `Scene DSL v0.1` schema.
- [ ] Train and benchmark specialist model on `packages/eval`; wire checkpoint inference into the Phase 1 video-to-3D pipeline.

---

## Phase 3 — Open-Weight DSL-Native LLM (`ml/dsl-llm/`)

- [x] Create isolated `ml/dsl-llm/pyproject.toml` for open-weight LLM/VLM training (SFT, DPO, GRPO).
- [x] Implement trajectory logger for Phase 0 MCP/CLI authoring sessions (only saving trajectories passing `validate_dsl` + `sdsl verify`).
- [x] Combine logged trajectories with Phase 1/2 synthetic & reverse-exported scenes into an SFT corpus.
- [x] Build Error-Chain DPO generator that injects controlled syntax, out-of-bounds, SAT penetration, floating-object, and dangling-`rel` errors into valid DSL scenes to produce `(chosen, rejected)` pairs.
- [x] Run SFT + Error-Chain DPO on an open-weight backbone (e.g., Qwen2.5-VL 7B–14B).
- [x] Implement GRPO / RLVR reward server calling `parse_dsl`, `find_collisions`, `compile_scene`, and `evaluate_scene` for verifiable layout + relation rewards.
- [x] Benchmark open-weight model against Phase 0 frontier-LLM baselines on authoring and iterative repair tasks.

---

## Phase 4 — Full 3D-Multimodal VLM (`ml/multimodal/`)

- [x] Create isolated `ml/multimodal/pyproject.toml` for `VGGT-1B-Commercial` / `VGGT-Omega` + VLM fusion training.
- [x] Build frozen 3D geometry feature extractor outputting dense multi-view 3D tokens and camera encodings from `VGGT-1B-Commercial` / `VGGT-Omega`.
- [x] Design and implement the 3D-to-VLM projector / fusion module (incorporating relation-aware object grounding patterns from `3DGraphLLM`).
- [ ] Train projector + VLM end-to-end on multi-view `(frames, ground_truth.sdsl)` pairs from the Phase 2/3 dataset.
- [ ] Evaluate end-to-end multi-view RGB $\rightarrow$ `Scene DSL v0.1` $\rightarrow$ OpenUSD/Rojo/Blender compilation on `packages/eval`.

---

## Cross-Cutting Backlog

- [x] Expand `registry/assets.yaml` with richer semantic classes, engine-native Unreal/Roblox material overrides, and external `.glb`/`.usd` mesh catalog entries.
- [x] Add `sdsl_core` support for Phase 1+ DSL extensions when needed (e.g., `stairs`, `bridge`, `heightmap`, `door`/`window` wall cutouts, `light` emitters) while preserving `v0.1` backward compatibility.
- [x] Add structured benchmark runner in `packages/eval` producing Markdown/JSON scorecards across phases.
