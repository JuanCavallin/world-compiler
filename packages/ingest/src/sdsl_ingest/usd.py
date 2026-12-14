from itertools import product
from pathlib import Path

from pxr import Gf, Tf, Usd, UsdGeom
from sdsl_compilers.openusd import _read_stage

from .geometry import assemble, fit


def ingest_usd(path):
    path = Path(path)
    try:
        stage = Usd.Stage.Open(str(path.resolve()))
    except Tf.ErrorException as exc:
        raise ValueError(f"Cannot open {path}") from exc
    if stage.GetDefaultPrim() and stage.GetDefaultPrim().GetCustomDataByKey("sdsl"):
        return _read_stage(stage)
    units = UsdGeom.GetStageMetersPerUnit(stage)
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    cache = UsdGeom.XformCache()
    records = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if prim.IsA(UsdGeom.Mesh):
            vertices = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            vertices = list(product((-half, half), repeat=3))
        else:
            extent = UsdGeom.Boundable(prim).GetExtentAttr().Get()
            if not extent:
                continue
            vertices = list(product(*zip(*extent)))
        if not vertices:
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        points = []
        for vertex in vertices:
            x, y, z = matrix.Transform(Gf.Vec3d(*vertex)) * units
            points.append((x, -z, y) if y_up else (x, y, z))
        records.append((prim.GetName(), fit(points), {}))
    return assemble(path.stem, records)
