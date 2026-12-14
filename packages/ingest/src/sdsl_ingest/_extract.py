"""Executed inside Blender only. Never saves the source file."""

import json
import sys
from math import radians
from pathlib import Path

import bpy
from mathutils import Vector


def capture(scene, points, folder):
    from _runtime import HEIGHT, WIDTH, canonical_cameras

    folder.mkdir(parents=True, exist_ok=True)
    low = Vector(tuple(map(min, zip(*points))))
    high = Vector(tuple(map(max, zip(*points))))
    center = (high - low) / 2
    camera = bpy.data.objects.new("Reference", bpy.data.cameras.new("Reference"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 3
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    for name, pos, target, scale in canonical_cameras(center, [p - low for p in points]):
        camera.location = pos + low
        camera.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        camera.data.clip_start = 0.001
        camera.data.clip_end = (pos - center).length + center.length + 1
        if scale:
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = scale
        else:
            camera.data.type = "PERSP"
            camera.data.angle = radians(50)
        scene.render.filepath = str(folder / f"{name}.png")
        bpy.ops.render.render(write_still=True)


def main():
    output, runtime, *references = sys.argv[sys.argv.index("--") + 1 :]
    sys.path.insert(0, runtime)
    scene = bpy.context.scene
    meshes = []
    points = []
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj.type != "MESH" or obj.hide_render or len(obj.data.vertices) < 3:
            continue
        vertices = [instance.matrix_world @ v.co for v in obj.data.vertices]
        material = None
        if mat := obj.active_material:
            shader = (
                next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if mat.node_tree
                else None
            )
            material = {
                "name": mat.name,
                "rgba": list(
                    shader.inputs["Base Color"].default_value if shader else mat.diffuse_color
                ),
                "roughness": shader.inputs["Roughness"].default_value if shader else mat.roughness,
            }
        points.extend(vertices)
        meshes.append(
            {
                "name": obj.name,
                "points": [list(v * scene.unit_settings.scale_length) for v in vertices],
                "material": material,
            }
        )
    Path(output).write_text(json.dumps(meshes), encoding="utf8")
    if references and points:
        capture(scene, points, Path(references[0]))


if __name__ == "__main__":
    main()
