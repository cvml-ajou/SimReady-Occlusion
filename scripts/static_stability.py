#!/usr/bin/env python3
"""01_sim-occ 전용. 결정론적(정적) 안정성 descriptor — sim noise 없음.
TripoSR +z-up 가정. 메시를 바닥(z=0)에 놓고:
 - contact_pts : z_min 근처 band의 정점 (접촉 후보)
 - support_polygon : contact_pts의 xy 볼록껍질 (받침 면적)
 - com_xy : volume center of mass의 xy 투영
 - margin : com_xy에서 support polygon 경계까지 부호거리(안쪽 +), footprint로 정규화
 - over_stability proxy : support_area / object_xy_area (클수록 납작/blob 쪽)
behavioral mismatch는 이 descriptor를 reference(un-occluded)와 비교해서 계산.
"""
import sys, json
import numpy as np
import trimesh
from shapely.geometry import Polygon, Point


def descriptor(path, band_frac=0.05, target=0.2):
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    m.apply_translation(-m.bounds.mean(axis=0))
    m.apply_scale(target / max(m.extents))
    V = m.vertices
    zmin = V[:, 2].min(); H = float(m.extents[2])
    band = V[V[:, 2] < zmin + band_frac * H]
    xy = band[:, :2]
    try:
        com = np.array(m.center_mass)[:2]
    except Exception:
        com = V.mean(axis=0)[:2]
    # support polygon
    hull2d = trimesh.path.polygons.projected(m, normal=[0, 0, 1]) if False else None
    pts = np.unique(np.round(xy, 5), axis=0)
    if len(pts) < 3:
        return {"path": path, "n_contact": int(len(band)), "support_area": 0.0,
                "margin_norm": -9.99, "footprint_obj_ratio": 0.0, "note": "받침 점 부족(불안정)"}
    poly = Polygon(pts).convex_hull
    obj_xy = Polygon(np.unique(np.round(V[:, :2], 5), axis=0)).convex_hull
    p = Point(com)
    inside = poly.contains(p)
    d_edge = p.distance(poly.exterior)
    foot = np.sqrt(poly.area) + 1e-9
    margin = (d_edge if inside else -d_edge) / foot
    return {"path": path.split('/')[-2] if '/' in path else path,
            "n_contact": int(len(band)),
            "support_area": round(float(poly.area), 5),
            "com_inside_support": bool(inside),
            "margin_norm": round(float(margin), 4),
            "footprint_obj_ratio": round(float(poly.area / (obj_xy.area + 1e-9)), 4)}


if __name__ == '__main__':
    out = [descriptor(p) for p in sys.argv[1:]]
    print(json.dumps(out, indent=2, ensure_ascii=False))
