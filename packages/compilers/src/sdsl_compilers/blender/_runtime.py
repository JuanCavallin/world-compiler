"""Standalone Blender 5.2+ renderer.

blender -b --factory-startup --python-exit-code 1 -P scene.py -- --output views
Add --mode rgb to hide marks or --pos 1 6 2 --look-at 4 1 1 for a single probe.
"""

import argparse
import json
import sys
from itertools import product
from math import radians, tan
from pathlib import Path

import blf
import bpy
import imbuf
import numpy as np
from mathutils import Vector

WIDTH, HEIGHT = 1080, 720
ASPECT = WIDTH / HEIGHT


def add_object(scene, name, data, position):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = position
    return obj


def material(name, spec, fog, depth_range):
    mat = bpy.data.materials.new(name)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    surface = nodes["Principled BSDF"]
    color = (*(c**2.2 for c in spec["color"]), 1)
    mat.diffuse_color = color
    surface.inputs["Base Color"].default_value = color
    surface.inputs["Roughness"].default_value = spec["roughness"]
    surface.inputs["Emission Color"].default_value = color
    surface.inputs["Emission Strength"].default_value = spec["emission"]
    if depth_range or fog:
        camera = nodes.new("ShaderNodeCameraData")
        fade = nodes.new("ShaderNodeMapRange")
        emission = nodes.new("ShaderNodeEmission")
        output = nodes["Material Output"].inputs["Surface"]
        link(camera.outputs["View Z Depth"], fade.inputs["Value"])
        if depth_range:
            # Linear Z depth. Near surfaces are white and the far plane is black.
            fade.inputs["From Max"].default_value = depth_range
            fade.inputs["To Min"].default_value = 1
            fade.inputs["To Max"].default_value = 0
            link(fade.outputs[0], emission.inputs[0])
            link(emission.outputs[0], output)
        else:
            mix = nodes.new("ShaderNodeMixShader")
            fade.inputs["From Max"].default_value = 30 / fog
            emission.inputs[0].default_value = (0.12, 0.16, 0.24, 1)
            link(fade.outputs[0], mix.inputs[0])
            link(surface.outputs[0], mix.inputs[1])
            link(emission.outputs[0], mix.inputs[2])
            link(mix.outputs[0], output)
    return mat


def add_box(scene, item, fog, depth_range):
    entity, box = item["entity"], item["box"]
    name = entity["id"]
    vertices = list(product(*[(-d / 2, d / 2) for d in box["size"]]))
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    obj = add_object(scene, name, mesh, box["center"])
    obj.rotation_euler = (0, -radians(box["pitch"]), radians(box["yaw"]))
    obj["sdsl"] = json.dumps(entity)
    if entity["kind"] == "trigger":
        obj.hide_render = True
        obj.display_type = "WIRE"
    else:
        mesh.materials.append(material(name, item["material"], fog, depth_range))
        if not depth_range:
            bevel = obj.modifiers.new("Edge highlights", "BEVEL")
            bevel.width = min(0.024, min(box["size"]) / 8)
            bevel.segments = 3
    return obj


def build_scene(name, lighting, items, depth_range):
    # A separate scene keeps the current file intact if run from Blender's editor.
    scene = bpy.data.scenes.new(name)
    bpy.context.window.scene = scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1 if depth_range else 3
    scene.cycles.use_denoising = not depth_range
    scene.cycles.max_bounces = 2
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.dither_intensity = 0
    scene.world = bpy.data.worlds.new(name)
    background = scene.world.node_tree.nodes["Background"]
    if depth_range:
        scene.view_settings.view_transform = "Raw"
        background.inputs["Strength"].default_value = 0
    else:
        neon = "neon" in lighting["mood"].lower()
        # Light the shadowed faces while keeping a dark backdrop for annotations.
        world = scene.world.node_tree
        rays = world.nodes.new("ShaderNodeLightPath")
        mix = world.nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = (0.36, 0.52, 0.83, 1) if neon else (0.58, 0.66, 0.75, 1)
        mix.inputs[2].default_value = (0.006, 0.012, 0.024, 1)
        world.links.new(rays.outputs["Is Camera Ray"], mix.inputs[0])
        world.links.new(mix.outputs[0], background.inputs[0])
        sun = add_object(scene, "Sun", bpy.data.lights.new("Sun", "SUN"), (0, 0, 0))
        sun.rotation_euler = Vector(lighting["sun_dir"]).to_track_quat("-Z", "Y").to_euler()
        sun.data.energy = 4.5
        sun.data.angle = radians(10)
        if neon:
            sun.data.color = (0.58, 0.76, 1.0)
    objects = [add_box(scene, item, lighting["fog"], depth_range) for item in items]
    scene.camera = add_object(scene, "View", bpy.data.cameras.new("View"), (0, 0, 0))
    bpy.context.view_layer.update()
    return scene, objects


def canonical_cameras(center, points):
    """Fit the actual frustum against all scene vertices, including raised ramps."""
    directions = [
        (0, 0, 1),
        (0, -1, 0),
        (1, 0, 0),
        (1, -0.12, 0.55),
        (-1, 0.4, 0.68),
        (0.34, 1, 1.8),
    ]
    names = ["top", "front", "side", "corner_1", "corner_2", "corner_3"]
    for index, (name, direction) in enumerate(zip(names, directions)):
        axis = Vector(direction).normalized()
        inverse = (-axis).to_track_quat("-Z", "Y").inverted()
        local = [inverse @ (point - center) for point in points]
        span = [1.10 * max(abs(p.x), ASPECT * abs(p.y)) for p in local]
        if index < 3:
            yield name, center + axis * (2 * center.length + 1), center, 2 * max(span)
        else:
            distance = max(p.z + r / tan(radians(25)) for p, r in zip(local, span))
            yield name, center + axis * distance, center, None


def clip_edge(a, b):
    """Clip against all six planes before dividing by W for close-up probes."""
    for axis in range(3):
        for sign in (-1, 1):
            da, db = a.w + sign * a[axis], b.w + sign * b[axis]
            if da < 0 and db < 0:
                return None
            if da < 0:
                a = a.lerp(b, da / (da - db))
            elif db < 0:
                b = b.lerp(a, db / (db - da))
    return [((p.x / p.w + 1) * (WIDTH - 1) / 2, (p.y / p.w + 1) * (HEIGHT - 1) / 2) for p in (a, b)]


def line(pixels, start, end, color, opacity=1):
    steps = 2 + int(max(abs(start[0] - end[0]), abs(start[1] - end[1])))
    x, y = np.linspace(start, end, steps).round().astype(int).T
    x, y = x.clip(0, WIDTH - 1), y.clip(0, HEIGHT - 1)
    pixels[y, x, :3] = (1 - opacity) * pixels[y, x, :3] + opacity * np.array(color)


def position_label(text, anchor, occupied):
    blf.size(0, 17)
    tw, _ = blf.dimensions(0, text)
    size = min(17, int(17 * (WIDTH - 60) / tw))
    blf.size(0, size)
    width = int(blf.dimensions(0, text)[0]) + 22
    x = min(max(8, int(anchor[0] - width / 2)), WIDTH - width - 8)
    for distance in range(0, HEIGHT, 34):
        for direction in (1, -1):
            y = int(anchor[1]) + direction * (distance + 14) - (28 if direction < 0 else 0)
            if 8 <= y < HEIGHT - 36 and not any(
                y < top + 4 and y + 28 > bottom - 4 and x < right + 4 and x + width > left - 4
                for left, right, bottom, top in occupied
            ):
                occupied.append((x, x + width, y, y + 28))
                return x, y, width, size
    return x, min(max(8, int(anchor[1])), HEIGHT - 36), width, size


def draw_marks(camera, objects, path, wireframe):
    graph = bpy.context.evaluated_depsgraph_get()
    projection = (
        camera.calc_matrix_camera(graph, x=WIDTH, y=HEIGHT) @ camera.matrix_world.inverted()
    )
    image = imbuf.new((WIDTH, HEIGHT)) if wireframe else imbuf.load(path)
    labels = []
    anchors = []
    occupied = []
    with image.with_buffer(write=True) as raw:
        pixels = np.asarray(raw)
        if wireframe:
            pixels[:] = (10, 20, 35, 255)
        for obj in objects:
            entity = json.loads(obj["sdsl"])
            color = {
                "spawn": (84, 255, 162),
                "trigger": (255, 183, 78),
                "box": (255, 132, 201),
                "ramp": (101, 226, 255),
            }.get(entity["kind"], (153, 194, 226))
            transform = projection @ obj.matrix_world
            corners = [transform @ v.co.to_4d() for v in obj.data.vertices]
            points = []
            for edge in obj.data.edges:
                a, b = edge.vertices
                if segment := clip_edge(corners[a], corners[b]):
                    points.extend(segment)
                    line(pixels, *segment, color, 1 if wireframe else 0.73)
            if points and not wireframe:
                anchor = np.mean(points, axis=0)
                if entity["kind"] in ("box", "spawn"):
                    left, bottom = np.min(points, axis=0)
                    right, top = np.max(points, axis=0)
                    # Avoid masking the very props the labels identify.
                    if top - bottom < HEIGHT / 3:
                        occupied.append((left, right, bottom, top))
                        anchor[1] = top
                elif entity["kind"] == "flat":
                    anchor = min(points, key=lambda p: p[1])
                text = f"[{entity['id']}]"
                anchors.append((text, anchor, color))
        for text, anchor, color in anchors:
            x, y, width, size = position_label(text, anchor, occupied)
            labels.append((text, x, y, width, size, color))
            line(pixels, anchor, (x + width / 2, y + 14), color)
        for _, x, y, width, _, color in labels:
            pixels[y : y + 28, x : x + width, :3] = (10, 20, 35)
            pixels[y : y + 28, x : x + 4, :3] = color
    with blf.bind_imbuf(0, image):
        blf.color(0, 1, 1, 1, 1)
        for text, x, y, _, size, _ in labels:
            blf.size(0, size)
            blf.position(0, x + 12, y + 8, 0)
            blf.draw_buffer(0, text)
    imbuf.write(image, filepath=path)


def main(name, bounds, lighting, items):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "views")
    parser.add_argument("--mode", default="som", choices=["rgb", "som", "depth", "wireframe"])
    parser.add_argument("--pos", nargs=3, type=float)
    parser.add_argument("--look-at", nargs=3, type=float)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if bool(args.pos) != bool(args.look_at) or (args.pos and args.pos == args.look_at):
        parser.error("--pos and --look-at must be distinct and provided together")
    args.output.mkdir(parents=True, exist_ok=True)
    center = Vector(bounds) / 2
    depth_range = None
    if args.mode == "depth":
        depth_range = (
            (Vector(args.pos) - center).length + center.length + 1
            if args.pos
            else 6 * center.length + 1
        )
    scene, objects = build_scene(name, lighting, items, depth_range)
    points = [Vector(p) for p in product(*[(0, d) for d in bounds])]
    points.extend(obj.matrix_world @ Vector(v.co) for obj in objects for v in obj.data.vertices)
    views = canonical_cameras(center, points)
    if args.pos:
        views = [("probe", Vector(args.pos), Vector(args.look_at), None)]
    camera = scene.camera
    for view, pos, target, scale in views:
        camera.location = pos
        camera.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        camera.data.clip_start = 0.001
        camera.data.clip_end = (pos - center).length + center.length + 1
        if scale:
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = scale
        else:
            camera.data.type = "PERSP"
            camera.data.angle = radians(50)
        bpy.context.view_layer.update()
        path = str(args.output / f"{view}.png")
        if args.mode != "wireframe":
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
        if args.mode in ("wireframe", "som"):
            draw_marks(camera, objects, path, args.mode == "wireframe")
