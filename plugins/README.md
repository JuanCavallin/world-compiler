# Editor bridges

Both workflows are local. Test with a copy of your level. The scripts have
been checked outside the editors and still need interactive integration tests.

## Roblox Studio

1. Build `rojo build plugins/roblox-studio/default.project.json -o SceneSync.rbxmx`
   and install the resulting local plugin in Studio.
2. From the workspace run `uv run python plugins/roblox-studio/bridge.py`.
   This starts a loopback receiver on port 41981. Stop it when done.
3. Select a complete model or a collection of parts and click **Verify selection**.
   Grant the plugin localhost access when requested. The receiver validates and
   round-trips the selection, writing the latest success in `artifacts/studio`.
4. To preview updates use `rojo serve artifacts/studio/sync.project.json`
   after the first successful export and connect the Rojo Studio plugin.
   Reserve `Workspace.Verified` for this preview. Subsequent exports replace it.

Only select a complete SDSL model to preserve its original header. For arbitrary
parts the importer approximates geometry and retains supported string attributes
and tags. This bridge does not preserve scripts or arbitrary game state.

## Unreal Editor

Enable the Python Editor Script and USD Importer plugins. In the editor Python
console use `runpy.run_path` to load the module by absolute path.

```python
import runpy

bridge = runpy.run_path("C:/Projects/world-compiler/plugins/unreal-editor/sdsl_bridge.py")
actor = bridge["open_stage"]("C:/Levels/sample.usda")
draft = bridge["export_level"](
    "C:/Levels/edit.usda", "C:/Projects/world-compiler/.venv/Scripts/sdsl.exe", selected=True
)
```

Select native level actors for export. Omit `selected=True` to export the
editor world. Use a new output directory to isolate asset files. USD stage
actors and native level exports are distinct workflows. Save edits to the
original USD layer through the USD Stage editor if you need its custom data.
Use `sdsl ingest` on that saved file.
