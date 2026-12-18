# Stairs, bridges, heightmaps and lights

Write these calls in the `objects` list. See [the terrace](../examples/terrace.sdsl)
for a complete scene. The parser expands each call into ordinary `box`
entities before checking references and bounds. The expanded scene uses
the usual collision checks. Existing engine readers can load those boxes.
Dumping or reimporting the scene preserves the boxes and their metadata.
Keep the authored file if you want to edit a whole staircase or grid later.

| Call | Geometry and units |
|---|---|
| `stairs` | `pos` is the bottom centre of the first step. `step=[run,width,rise]` gives the dimensions of the first solid tread in metres. Each subsequent step rises once more from the same base. `steps` accepts integers from 1 through 256. `direction` accepts `"x"` (default), `"-x"`, `"y"` or `"-y"`. |
| `bridge` | `p0` and `p1` are the ends of the top centreline, at the same elevation. The deck extends half of `width` on each side and `thick` downwards. For a sloping surface use a ramp. |
| `heightmap` | `pos` is the bottom centre of the first cell. `cell=[dx,dy]` gives the horizontal dimensions. The rectangular `heights` array gives nonnegative column heights in metres. Columns progress along +X and rows along +Y. Zero leaves a gap. Supply at least one positive height and at most 4,096 cells. |
| `light` | `pos` is the bottom centre of an emissive box of the given `size`. Choose `style="warm_glow"`, `"neutral_glow"` (default) or `"cool_glow"`. Lights default to `collision=false`. Blender and OpenUSD use surface emission and Rojo uses Neon. No separate point light is created. |

The first generated box keeps the supplied ID. Later boxes add `_2`,
`_3` and so on in declaration order, skipping empty cells. You can use
the resulting IDs in relations. Avoid conflicts with other IDs. Zone,
tags and relations apply to each generated box.

Run `uv run sdsl verify examples/terrace.sdsl` to check both exchange
formats, or `uv run sdsl render examples/terrace.sdsl --mode rgb` to render
the six views in Blender.
