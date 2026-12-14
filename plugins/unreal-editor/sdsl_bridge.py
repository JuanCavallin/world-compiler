"""Run in Unreal Editor with Python and USD Importer enabled."""

import subprocess
from pathlib import Path

import unreal


def open_stage(path):
    path = Path(path).resolve(strict=True)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_class(unreal.UsdStageActor, unreal.Vector(0, 0, 0))
    actor.set_root_layer(str(path))
    return actor


def export_level(path, sdsl, selected=False):
    """Export the editor world or selected actors and check the generated draft."""
    path = Path(path).resolve()
    draft = path.with_suffix(".sdsl")
    if path.suffix != ".usda" or path.exists() or draft.exists():
        raise ValueError("Choose an unused .usda basename")
    path.parent.mkdir(parents=True, exist_ok=True)
    task = unreal.AssetExportTask()
    task.object = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    task.filename = str(path)
    task.automated = True
    task.prompt = False
    task.selected = selected
    task.options = unreal.LevelExporterUSDOptions()
    if not unreal.Exporter.run_asset_export_task(task) or not path.is_file():
        raise RuntimeError(f"USD level export failed: {task.errors}")
    subprocess.run([str(sdsl), "ingest", str(path), "-o", str(draft)], check=True, timeout=300)
    subprocess.run(
        [str(sdsl), "verify", str(draft), "-o", str(path.parent / "verified")],
        check=True,
        timeout=300,
    )
    return draft
