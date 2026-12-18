# Game-Native 3D Scene DSL & Multi-Engine Compiler Stack

Phase 0 deterministic compiler stack for authoring, validating, visually inspecting, and round-trip compiling 3D game scenes from a compact Scene DSL (`v0.1`) into Unreal Engine (OpenUSD `.usda`), Roblox Studio (Rojo `.model.json` / `.rbxmx`), and headless Blender (`bpy` renders with Set-of-Mark overlays).

## Coordinate Standard

- **Scene DSL / IR**: Right-handed, **Z-up**, **metres**, coordinates quantized to `0.01 m`.
- **OpenUSD (`openusd`)**: Z-up, **centimetres** (`× 100`), `UsdPreviewSurface` materials, `UsdPhysics.CollisionAPI`.
- **Rojo (`rojo`)**: **Y-up**, **studs** (`1 stud = 0.28 m`, Y/Z swapped in world & local basis).
- **Blender (`blender`)**: Z-up, **metres** (`1:1`), standalone `bpy` script for headless canonical & probe rendering.

## Workspace Layout

- `packages/dsl-core` (`sdsl_core`): Pydantic v2 `SceneIR`, YAML + Lark parser (`parse_dsl`, `dump_dsl`, `DSLError`), 15-axis 3D OBB SAT collision oracle (`find_collisions`), and zone query helpers (`inspect_dsl`, `validate_dsl`, `select_zone`).
- `packages/compilers` (`sdsl_compilers`): Deterministic backends for `openusd`, `rojo`, and `blender`, shared material/class fallback catalog loader (`registry.py`), and transform reconstruction (`read_scene`).
- `packages/eval` (`sdsl_eval`): Exact 3D oriented bounding-box IoU (`obb_iou`), scene evaluation (`evaluate_scene`), and unit/integration test suite.
- `apps/cli` (`sdsl_cli` / `sdsl`): Local CLI for `validate`, `compile`, `verify`, and `render`.
- `apps/mcp-server` (`sdsl_mcp`): Stdio MCP server exposing `validate_dsl`, `compile_dsl`, `render_canonical_views`, `render_view`, and `get_zone_dsl`.
- `registry/assets.yaml`: Fallback colors, roughness, emission, and optional mesh hints for semantic classes, materials, styles, and entity kinds.
- `examples/`: `cyberpunk_alley_01.sdsl` (verified layout) and `cyberpunk_alley_01.draft.sdsl` (initial draft with a 3.45 cm wall/dumpster overlap caught by the collision oracle).

## Usage

Install workspace packages with `uv`:

```bash
uv sync --all-packages
```

### CLI (`sdsl`)

```bash
# Validate syntax, bounds, relations, and 3D OBB collisions
uv run sdsl validate examples/cyberpunk_alley_01.sdsl

# Compile to OpenUSD (.usda), Rojo (.model.json or .rbxmx), or Blender (.py)
uv run sdsl compile examples/cyberpunk_alley_01.sdsl -t openusd -o artifacts/alley.usda
uv run sdsl compile examples/cyberpunk_alley_01.sdsl -t rojo -o artifacts/alley.model.json

# Verify round-trip geometry (IoU >= 0.99), collisions, relations, and semantics
uv run sdsl verify examples/cyberpunk_alley_01.sdsl -o artifacts/verified

# Render six canonical SoM views or an on-demand camera probe (requires Blender)
uv run sdsl render examples/cyberpunk_alley_01.sdsl -o artifacts/views
uv run sdsl render examples/cyberpunk_alley_01.sdsl -o artifacts/views --pos 1 6 2 --look-at 5 1 1 --mode som
```

### MCP Server (`sdsl-mcp`)

Run the stdio server:

```bash
uv run sdsl-mcp
```

Exposed tools:
1. `validate_dsl(dsl_text)` — schema, bounds, relation, and symbolic OBB penetration checks.
2. `compile_dsl(dsl_text, target)` — compiles a collision-free scene to `blender`, `openusd`, or `rojo`.
3. `render_canonical_views(dsl_text, overlay_ids=True)` — renders `top`, `front`, `side`, `corner_1`, `corner_2`, and `corner_3` PNGs.
4. `render_view(dsl_text, pos, look_at, mode="rgb")` — camera probe supporting `rgb`, `som`, `depth`, and `wireframe`.
5. `get_zone_dsl(scene_id, zone_id)` — returns a bounded zone subtree, section, or `"*"` with transitive `rel` targets.

## Testing & Packaging

```bash
# Run full suite (83 tests, including Blender headless, Rojo CLI, OpenUSD, and MCP stdio)
uv run pytest

# Run fast suite without Blender
uv run pytest -m "not blender"

# Lint and format check
uv run ruff check .
uv run ruff format --check .

# Build all workspace distributions
uv build --all-packages
```

## Roadmap & TODO

- [docs/PLAN.md](docs/PLAN.md) — Full architecture roadmap across Phases 0–4.
- [docs/TODO.md](docs/TODO.md) — Actionable milestone checklist and backlog.

## Importing existing levels

```powershell
uv run sdsl ingest level.usdc -o artifacts/level.sdsl
uv run sdsl ingest arena.rbxmx -o artifacts/arena.sdsl
uv run sdsl ingest room.blend --references artifacts/views -o artifacts/room.sdsl
uv run sdsl verify artifacts/room.sdsl
```

Use trusted local levels. The Blender reader launches a background process with
automatic Python execution disabled. It samples evaluated mesh vertices and
records the active material name, base color and roughness. The optional six
reference views use the source lighting. Textures and shader graphs are not baked.

SDSL stages and models use their embedded metadata. For other files the importer
fits boxes to meshes or reads part transforms, translates the level into positive
coordinates and infers structural primitives. Expect approximations for rotated
squares, arbitrary pitch or roll, non-box parts and offset slabs. Roblox tags
are normalized to identifiers. The XML reader handles string attributes up to
the first unsupported attribute type. Check the generated draft before use.
Collisions produce a nonzero exit status and leave the draft available for edits.

## Comparing predictions

Run `uv run python -m sdsl_eval.benchmark data/truth data/predictions artifacts/report`.
The directories must use matching relative paths. Each reference must be valid.
Missing, invalid and failed round trips appear as failures in `scores.json` and
`scores.md` and cause a nonzero exit. Recall uses ID and kind. Elevation MAE
uses matched slab heights and ramp endpoints. Slope MAE uses matched ramps
in degrees. A null error means there were no matching samples.

For aligned reference and candidate PNGs, call
`sdsl_eval.perceptual.render_ssim(reference, candidate)`. The optional
`sdsl-eval[images]` dependencies are included in the development workspace.

## Synthetic obstacle courses

`uv run python -m sdsl_ingest.synthetic data/courses --start 0 --count 1`
creates a new directory per seed after validation and both engine round trips.
Each contains ground truth, 32,768 metric XYZ samples weighted by surface area,
six RGB views, six marked views and six normalized depth PNGs. The generator
samples full solid surfaces including occluded faces and omits gameplay markers.
It leaves existing shards untouched.

For terrain and lighting examples, see [stairs, bridges, heightmaps and emissive lights](docs/STRUCTURES.md).
