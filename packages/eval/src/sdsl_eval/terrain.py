"""Additional diagnostics for matched terrain and gameplay IDs."""

from math import atan2, degrees, dist
from statistics import fmean


def terrain_metrics(pred, gt):
    items = {item.id: item for item in pred.entities}

    def matched(entity):
        return entity.id in items and items[entity.id].kind == entity.kind

    def recall(group):
        return sum(map(matched, group)) / len(group) if group else 1.0

    def slope(ramp):
        return degrees(atan2(ramp.p1[2] - ramp.p0[2], dist(ramp.p0[:2], ramp.p1[:2])))

    elevations = []
    slopes = []
    for item in gt.terrain:
        if not matched(item):
            continue
        candidate = items[item.id]
        if item.kind == "flat":
            elevations.append(abs(item.z - candidate.z))
        else:
            direct = dist(item.p0, candidate.p0) + dist(item.p1, candidate.p1)
            reverse = dist(item.p0, candidate.p1) + dist(item.p1, candidate.p0)
            if reverse < direct:
                candidate = candidate.model_copy(update={"p0": candidate.p1, "p1": candidate.p0})
            slopes.append(abs(slope(item) - slope(candidate)))
            elevations.extend(
                [abs(item.p0[2] - candidate.p0[2]), abs(item.p1[2] - candidate.p1[2])]
            )
    return {
        "terrain_recall": recall(gt.terrain),
        "gameplay_recall": recall(gt.gameplay),
        "elevation_mae_m": fmean(elevations) if elevations else None,
        "slope_mae_deg": fmean(slopes) if slopes else None,
    }
