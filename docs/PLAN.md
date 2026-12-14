# Project Plan & Architecture Roadmap

## 1. Goal & Architectural Thesis

Build a reusable **3D-to-Structured-Language Compiler Stack** that turns natural-language prompts, existing 3D levels, or gameplay videos into a compact, deterministic **Game-Native Scene DSL**, validates geometry and semantics symbolically, and compiles back to target engines:

- **Unreal Engine** via OpenUSD (`.usda`, Z-up centimetres)
- **Roblox Studio** via Rojo (`.model.json` / `.rbxmx`, Y-up studs)
- **Blender** via standalone `bpy` scripts (Z-up metres, headless canonical & Set-of-Mark renders)

By centering every workflow on a single canonical `SceneIR` and text DSL (`v0.1`), four progressive projects share the exact same parser, collision oracle, compilers, and evaluation suite:

1. **Project 1 (Phase 0 — MVP, Complete)**: Closed-loop frontier-LLM authoring via CLI and MCP server with zero ML training.
2. **Project 2 (Phase 2)**: A 3D-only specialist model (metric point cloud $\rightarrow$ Scene DSL).
3. **Project 3 (Phase 3)**: An open-weight DSL-native LLM trained with SFT + Error-Chain DPO + GRPO/RLVR.
4. **Project 4 (Phase 4)**: A 3D-multimodal VLM pairing a frozen geometry backbone (`VGGT` / `VGGT-Omega`) with a lightweight projector.

### Gaps Addressed Beyond Indoor-Only DSLs

Existing structured 3D languages (such as `SpatialLM`, `SceneScript`, and `3DGraphLLM`) focus primarily on static, flat-floor indoor architecture. This stack explicitly models:

- **Outdoor terrain & multi-level verticality**: `flat` slabs and sloped `ramp` segments with exact endpoint elevation and width.
- **Gameplay semantics & affordances**: `spawn` pads, `trigger` volumes with `event` names, `collision` flags, `tags` (e.g., `climbable`, `destructible`), and interactive `state`.
- **Lighting & style control**: `sun_dir`, `fog`, `mood`, semantic `class`, `mat`, and `style` resolved via `registry/assets.yaml`.
- **True round-trip compilation**: `SceneIR` $\rightarrow$ engine artifact $\rightarrow$ transform & metadata readback $\rightarrow$ `SceneIR` with 3D OBB IoU $\ge 0.99$ and zero semantic drift.
- **Permissive ownership**: Clean-room implementation avoiding non-commercial dataset/code lock-in (e.g., SceneScript's CC BY-NC license).

---

## 2. Two-Tier Monorepo Architecture

```text
world-compiler/
├── pyproject.toml              # Tier 1 uv workspace (packages/*, apps/*; excludes ml/*)
├── uv.lock
├── registry/assets.yaml        # Class, material, style, and kind fallbacks + mesh hints
├── examples/                   # Verified and draft .sdsl scene fixtures
├── docs/                       # PLAN.md and TODO.md
├── packages/
│   ├── dsl-core/               # SceneIR, Lark+YAML parser, 15-axis SAT OBB checker, zone queries
│   ├── compilers/              # OpenUSD (.usda), Rojo (.model.json/.rbxmx), Blender (bpy) + readback
│   ├── eval/                   # Exact 3D OBB IoU, semantic diffing, relation accuracy, test suite
│   └── ingest/                 # [Phase 1] Engine level exporters + SLAM/VGGT adapters
├── apps/
│   ├── cli/                    # `sdsl` CLI (validate, compile, verify, render)
│   └── mcp-server/             # `sdsl-mcp` stdio MCP server (5 tools)
├── plugins/                    # [Phase 1] Non-Python engine bridges
│   ├── roblox-studio/          # Luau plugin + Rojo project templates
│   └── unreal-editor/          # Unreal Editor Python USD Stage bridge
├── ml/                         # [Phases 1-4] Isolated GPU/CUDA subprojects (separate envs)
│   ├── 3d-encoder/             # Video-to-3D + SpatialLM1.1-Qwen-0.5B fine-tuning
│   ├── dsl-llm/                # SFT + Error-Chain DPO + GRPO/RLVR
│   └── multimodal/             # Frozen VGGT/VGGT-Omega tokens + VLM projector
└── refs/                       # Gitignored reference clones (SpatialLM, scenescript, 3DGraphLLM,
                                # MASt3R-SLAM, vggt, vggt-omega, rojo.exe)
```

### Dependency Isolation Rules

- **Tier 1 (`pyproject.toml` uv workspace)**: Lightweight pure-Python + `usd-core` + `mcp` + `pydantic` + `lark` + `pyyaml`. Never add PyTorch, CUDA, or ML training packages here.
- **Tier 2 (`ml/*`)**: Each ML subproject owns its own `pyproject.toml` / container environment so heavy GPU dependencies never break `sdsl` or `sdsl-mcp`.

---

## 3. Universal Coordinate Standard & Engine Conversions

Every DSL file uses one universal coordinate system: **right-handed, Z-up, metres**, quantized to `0.01 m` via `ROUND_HALF_UP`.

| Target | Up Axis | Units | Rotation / Axis Mapping |
| :--- | :--- | :--- | :--- |
| **Scene DSL / IR** | `+Z` | Metres (`m`) | Local `+X` along heading (`yaw` deg), positive `pitch` raises `+X` |
| **OpenUSD (`openusd`)** | `+Z` | Centimetres (`0.01 m`) | `to_unreal`: scale $\times 100$; `RotateXYZ(0, -pitch, yaw)` |
| **Rojo (`rojo`)** | `+Y` | Studs (`1 stud = 0.28 m`) | `to_roblox`: `(x, z, y) / 0.28`; `_change_basis` swaps Y/Z in world & local basis |
| **Blender (`blender`)** | `+Z` | Metres (`1:1`) | Direct `bpy` mesh + `rotation_euler = (0, -radians(pitch), radians(yaw))` |

---

## 4. Phased Delivery Plan

### Phase 0: Frontier-LLM Vertical Slice MVP — **Completed**

**Objective**: Prove end-to-end authoring, symbolic validation, visual inspection, iterative repair, and multi-engine round-trip compilation with zero ML training.

Implemented and verified components:
- `packages/dsl-core`: `SceneIR` Pydantic v2 models (`Lighting`, `Flat`, `Ramp`, `Wall`, `ObjectBox`, `Spawn`, `Trigger`), strict YAML + Lark parser (`parse_dsl`, `dump_dsl`, `DSLError`), 15-axis SAT OBB collision oracle (`find_collisions`), and zone/validation workflow (`inspect_dsl`, `validate_dsl`, `check_scene`, `select_zone`).
- `registry/assets.yaml` & `packages/compilers/registry.py`: Color, roughness, emission, and mesh hint resolution across kinds, classes, materials, and styles (bundled into wheels via `hatch_build.py`).
- `packages/compilers`: Deterministic `openusd`, `rojo` (including `.rbxmx` via Rojo CLI), and standalone headless `blender` (`top`, `front`, `side` orthographic + 3 corner perspective views with Set-of-Mark `[id]` boxes, plus `rgb`, `som`, `depth`, `wireframe` camera probes), with `read_scene` transform reconstruction.
- `packages/eval`: Exact 3D OBB IoU (`obb_iou`), relation Jaccard accuracy, collision count, `_semantic_differences`, and 83 passing tests.
- `apps/cli` & `apps/mcp-server`: `sdsl` CLI (`validate`, `compile`, `verify`, `render`) and `sdsl-mcp` stdio server exposing `validate_dsl`, `compile_dsl`, `render_canonical_views`, `render_view`, and `get_zone_dsl`.

---

### Phase 1: Ingestion, Editor Bridges & Video-to-3D Front-End

**Objective**: Convert existing 3D levels and raw gameplay videos into valid `SceneIR` + canonical reference views so LLMs can inspect, edit, and recompile real worlds.

1. **Engine Exporters (`packages/ingest/`)**
   - **OpenUSD / Blender importer**: Traverse arbitrary `.usda`/`.usdc`/`.blend` level meshes, extract world-space OBBs (principal axes / extents), infer `flat` slabs, `wall` segments, `ramp` slopes, and `box` props, and emit canonical `SceneIR` + reference renders.
   - **Rojo / Roblox Studio importer**: Parse `.model.json` / `.rbxmx` part trees (`Part`, `SpawnLocation`, attributes, tags, `CFrame`, `Size`) back into `SceneIR` even when authored outside `sdsl` (tolerant heuristic fitting alongside strict `_exchange.py`).
   - **Perceptual render diffing (`packages/eval/`)**: Add LPIPS / SSIM render comparison utilities comparing re-compiled canonical views against reference engine captures.
2. **Engine Editor Bridges (`plugins/`)**
   - **`plugins/roblox-studio/`**: Luau Studio plugin + Rojo `default.project.json` templates to sync live Studio edits and trigger `sdsl` verification.
   - **`plugins/unreal-editor/`**: Unreal Editor Python bridge for importing/exporting `/World` USD stages and syncing `sdsl` metadata/collisions.
3. **Video-to-3D Inference Pipeline (`ml/3d-encoder/`)**
   - Wrap `MASt3R-SLAM` (`refs/MASt3R-SLAM`) and/or `VGGT` / `VGGT-Omega` (`refs/vggt`, `refs/vggt-omega`) to recover metric Z-up point clouds and camera extrinsics/intrinsics from `.mp4` gameplay clips or multi-view image sequences.
   - Run pretrained `SpatialLM1.1-Qwen-0.5B` (`refs/SpatialLM`) on the Z-up point cloud to emit initial `Wall`, `Door`, `Window`, and `Bbox` primitives (`refs/SpatialLM/code_template.txt`).
   - Build a deterministic adapter mapping `SpatialLM` primitives into `SceneIR` (snapping to `0.01 m`, checking bounds, and repairing initial overlaps via `find_collisions`).
   - Run a lightweight keyframe VLM pass over projected 2D crops to populate `class`, `mat`, `style`, gameplay affordances (`tags`, `spawn`, `trigger`), and `3DGraphLLM`-style spatial relations (`against`, `next_to`, `on_top_of`, `facing`, `inside`, `above`, `below`).

---

### Phase 2: 3D-Only Specialist Model (`ml/3d-encoder/`)

**Objective**: Replace indoor-biased off-the-shelf 3D parsers with a specialist model trained on game environments containing terrain, ramps, multi-level geometry, and gameplay semantics.

1. **Synthetic Game-World Dataset Generator (`packages/ingest/` + `packages/compilers/`)**
   - Procedurally generate diverse scenes (alleys, courtyards, multi-tier arenas, obstacle courses with `flat`, `ramp`, `wall`, `box`, `spawn`, `trigger`, `rel`, `zone`).
   - Filter every generated scene through `parse_dsl` and `find_collisions` so ground-truth DSL is 100% collision-free.
   - Export multi-view RGB + depth renders (Blender) and sampled Z-up metric point clouds (`.ply`) paired with canonical `dump_dsl(scene)` ground truth.
2. **Specialist Fine-Tuning (`ml/3d-encoder/`)**
   - Adapt the `SpatialLM` ShareGPT/LLaMA-Factory fine-tuning pipeline (`refs/SpatialLM/FINETUNE.md`, `configs/spatiallm_sft.yaml`) to the `Scene DSL v0.1` token/schema format with gravity-aligned (Z-up) random yaw augmentation.
   - Support both full fine-tuning and LoRA/QLoRA training configs for smaller VRAM budgets.
3. **Evaluation & Drop-In Upgrade (`packages/eval/`)**
   - Benchmark specialist predictions using `evaluate_scene` (3D OBB IoU, collision rate, relation accuracy) plus ramp slope/elevation error and terrain/gameplay class recall.
   - Expose the specialist checkpoint behind a clean CLI/MCP ingestion hook so Phase 0 workflows gain instant point-cloud-to-DSL initialization.

---

### Phase 3: Open-Weight DSL-Native LLM (`ml/dsl-llm/`)

**Objective**: Train an open-weight model (e.g., Qwen2.5-VL 7B–14B) to author, inspect, and repair `Scene DSL v0.1` autonomously without closed API dependencies.

1. **Trajectory Data Flywheel (SFT)**
   - Log verified Phase 0 MCP/CLI authoring sessions (prompt/canonical views $\rightarrow$ draft DSL $\rightarrow$ collision/render feedback $\rightarrow$ verified DSL) alongside reverse-exported Phase 1 levels.
   - Format multi-turn tool-use and single-turn DSL synthesis datasets in canonical `dump_dsl` form.
2. **Error-Chain DPO (SpatialGrammar Recipe)**
   - Programmatically inject controlled perturbations into verified scenes to construct `(chosen, rejected)` preference pairs:
     - Syntax / schema errors (bad types, unknown arguments, out-of-bounds coordinates)
     - Physical penetrations (nudging props into walls/neighbors, verified via `find_collisions`)
     - Floating / unsupported objects and broken `rel` edges (`dangling`, `self`, inconsistent relation semantics)
     - Iterative repair trajectories where the chosen completion resolves the symbolic oracle's exact error message.
3. **Verifiable Reinforcement Learning (GRPO / RLVR)**
   - Use the deterministic Phase 0 stack directly as the reward oracle:
     - Parse & schema validity (`parse_dsl`)
     - Collision-free layout (`len(find_collisions) == 0`, penalized smoothly by penetration depth)
     - Round-trip compilability (`openusd` & `rojo`)
     - Geometric & relational alignment (`evaluate_scene` 3D OBB IoU and relation accuracy against target layouts)

---

### Phase 4: Full 3D-Multimodal VLM (`ml/multimodal/`)

**Objective**: Bypass the lossy text-only / intermediate point-cloud bottleneck by feeding dense 3D geometry tokens directly from multi-view frames into an open-weight VLM.

1. **Frozen 3D Geometry Encoder**
   - Extract dense multi-view 3D geometry tokens, depth, and camera representations from a frozen `VGGT-1B-Commercial` (`refs/vggt`) or `VGGT-Omega` (`refs/vggt-omega`) backbone.
2. **3D-to-VLM Projector / Fusion Module**
   - Train a lightweight projector (MLP / Perceiver / Q-Former style adapter) mapping frozen 3D geometry tokens + 2D visual tokens into the open-weight VLM's embedding space, taking design cues from `3DGraphLLM` (`refs/3DGraphLLM`) for relation-aware object grounding.
3. **End-to-End Supervision & Benchmarking**
   - Train end-to-end on the `packages/ingest` + Phase 2 multi-view gameplay dataset to output verified `Scene DSL v0.1` directly from multi-view RGB frames.
   - Evaluate strictly on `packages/eval` (`iou_3d`, `collision_count`, `relation_accuracy`, `semantic_differences`, and round-trip engine verification).

---

## 5. Reference Repositories (`refs/`) & Licensing Notes

| Repo in `refs/` | Role in Stack | Key Adaptation / Caution |
| :--- | :--- | :--- |
| `SpatialLM` | Point-cloud-to-layout baseline & SFT pipeline (`FINETUNE.md`, `code_template.txt`) | Indoor-only `Wall`/`Door`/`Window`/`Bbox`; extend to terrain, ramps, gameplay |
| `scenescript` | Reference for compact parametric call syntax | **CC BY-NC** — study syntax patterns only; keep all code & weights clean-room |
| `3DGraphLLM` | Semantic relation modeling & scene-graph-to-LLM grounding | Inspiration for `rel` edge taxonomy (`against`, `next_to`, `on_top_of`, `facing`, etc.) |
| `MASt3R-SLAM` | Real-time dense SLAM from RGB video | Video-to-metric-point-cloud & pose front-end in `ml/3d-encoder/` |
| `vggt` | Feed-forward 3D transformer (CVPR 2025 Best Paper) | Use `VGGT-1B-Commercial` checkpoint for commercial-friendly 3D geometry tokens |
| `vggt-omega` | Memory-efficient VGGT successor (2–3$\times$ more frames) | Preferred high-frame-count geometry encoder when licensing permits |

---

## 6. Verification Gates Across All Phases

- **Gate 1 (Tier 1 CI — CPU)**: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -m "not blender"`, and `uv build --all-packages --offline` must pass on every commit.
- **Gate 2 (Engine Integration)**: `uv run pytest` (all 83+ tests including Blender headless canonical/probe renders and Rojo `.rbxmx` CLI builds) + `sdsl verify` with `iou_3d >= 0.99`, `collision_count == 0`, `relation_accuracy == 1.0`, and `semantic_differences == []`.
- **Gate 3 (ML Phases 1–4)**: Every generated DSL sample from `ml/*` must pass `validate_dsl` and `sdsl verify` before entering SFT/DPO datasets or benchmark leaderboards.
