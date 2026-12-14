# Authoring a cyberpunk alley

This replay calls the MCP tool handlers directly. The prompts describe each edit.
The results below summarize a local run with Blender.

**Author**  Build a 20 × 12 m alley with wet pavement, two concrete walls, a
ramp, a vending machine, a dumpster and a player start. Leave the centre clear.

**Draft 1**  Use [the alley source](cyberpunk_alley_01.sdsl) through the spawn line.

- `validate_dsl(draft)` returned valid with 7 entities and no errors or collisions.
- `render_canonical_views(draft)` returned 6 PNGs with ID overlays.

**Author**  Add an invisible ambush trigger across the middle of the alley.

**Draft 2**  Append the last line of the linked source.

- `validate_dsl(final)` returned valid with 8 entities and no errors or collisions.
- `render_canonical_views(final)` returned another 6 PNGs.
- `compile_dsl(final, "openusd")` and `compile_dsl(final, "rojo")` wrote
  `cyberpunk_alley_01.usda` and `cyberpunk_alley_01.model.json` in separate output folders.

I ran `uv run sdsl verify examples/cyberpunk_alley_01.sdsl` to rebuild and
read back both targets. Both scored 1.0 for each entity's IoU and relation
accuracy, with zero collisions and no semantic differences.
