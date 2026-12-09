#!/usr/bin/env python3
"""01 P2 v1: physics-guided support completion — 후보 샘플링 + sim-in-the-loop 채점.
대상: B(받침가림) recon. flat-cut 밴드(하단 BASE_FRAC*H)를 '생성 변수'로 두고
구조 후보 K개를 만들어 전부 물리 채점(thr_idx + margin)한다.
선택 규칙(oracle-select / reference-free prior)은 이 JSON 위에서 후처리로 계산
(비싼 시뮬은 여기서 한 번만).

후보 (K=8):
  raw       : 무보정 (baseline)
  taper     : v0 heuristic (측벽 경사 외삽)
  shrink60  : band xy -> 0.6 (스케일 계열)
  shrink40  : band xy -> 0.4
  flare130  : band xy -> 1.3 (챙 절단형 회복 방향)
  legs4     : 밴드 제거 + 단면 4모서리 원기둥 다리 (구조 계열)
  rim8      : 밴드 제거 + 단면 hull 경계 따라 8기둥 림
  pedestal  : 밴드 제거 + 중앙 원기둥 받침

usage: p2_sample.py {gso|abo}
출력: runs/p2_candidates_{ds}.json  (per-object per-candidate {thr_idx, margin})
재개 가능: partial 저장, 완료 물체 skip."""
# UPLOAD_ONLY: execution intentionally disabled in this submission copy.
raise RuntimeError("UPLOAD_ONLY: execution intentionally disabled.")

import os, sys, json, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
from scipy.spatial import ConvexHull

ROOT = '__UPLOAD_ONLY_PROJECT_ROOT__'
DS = sys.argv[1]
BENCH = f'{ROOT}/runs/{"gso_bench" if DS == "gso" else DS + "_bench"}'
GT = json.load(open(f'{ROOT}/runs/{DS}_eval.json'))['per_object']
OUTP = f'{ROOT}/runs/p2_candidates_{DS}.json'
LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NLEV = len(LEVELS)
BASE_FRAC = 0.25


def load_norm(path, mf=120000):
    if not os.path.exists(path):
        return None
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if len(m.faces) > mf:
        try:
            import fast_simplification as fs
            v, f = fs.simplify(np.asarray(m.vertices), np.asarray(m.faces), target_reduction=1 - mf / len(m.faces))
            m = trimesh.Trimesh(v, f, process=False)
        except Exception:
            pass
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def hull_at(m, z, dz=0.008):
    """z 근방 단면의 2D hull (poly Nx2, 중심). 없으면 (None, None)."""
    V = np.asarray(m.vertices)
    sl = V[(V[:, 2] > z - dz) & (V[:, 2] < z + dz)][:, :2]
    if len(sl) < 3:
        return None, None
    try:
        h = ConvexHull(sl)
        return sl[h.vertices], sl.mean(0)
    except Exception:
        return None, None


def band_scale(m, zcut, fb):
    mm = m.copy(); V = np.asarray(mm.vertices).copy()
    poly, c = hull_at(mm, zcut)
    if c is None:
        c = V[V[:, 2] < zcut][:, :2].mean(0) if (V[:, 2] < zcut).any() else np.zeros(2)
    sel = V[:, 2] < zcut
    t = np.clip((zcut - V[sel, 2]) / max(zcut, 1e-9), 0, 1)
    s = 1 + (fb - 1) * t
    V[sel, 0] = c[0] + (V[sel, 0] - c[0]) * s
    V[sel, 1] = c[1] + (V[sel, 1] - c[1]) * s
    mm = trimesh.Trimesh(V, mm.faces, process=False)
    mm.apply_translation([0, 0, -mm.bounds[0][2]])
    return mm


def taper_heuristic(m):
    H = float(m.extents[2]); zcut = BASE_FRAC * H

    def area(z):
        poly, _ = hull_at(m, z)
        if poly is None:
            return None
        try:
            return float(ConvexHull(poly).volume)
        except Exception:
            return None
    a1, a2, ac = area(zcut + 0.06 * H), area(zcut + 0.16 * H), area(zcut)
    if a1 is None or a2 is None or ac is None or a1 <= 0:
        return None
    w1, w2, wc = math.sqrt(a1), math.sqrt(a2), math.sqrt(max(ac, 1e-12))
    slope = (w1 - w2) / (0.10 * H)
    fb = float(np.clip((w1 - slope * (zcut + 0.06 * H)) / max(wc, 1e-9), 0.3, 1.2))
    return band_scale(m, zcut, fb)


def upper_part(m, zcut):
    """zcut 위쪽만 (cap 포함). 실패 시 None."""
    try:
        up = m.slice_plane([0, 0, zcut], [0, 0, 1], cap=True)
        if up is None or len(up.vertices) < 4 or len(up.faces) < 4:
            return None
        return up
    except Exception:
        return None


def cyl(r, z0, z1, cx, cy):
    c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=16)
    c.apply_translation([cx, cy, (z0 + z1) / 2])
    return c


def structural(m, kind):
    """밴드 제거 후 primitive 받침. kind in {legs4, rim8, pedestal}."""
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    up = upper_part(m, zcut)
    poly, c = hull_at(m, zcut)
    if up is None or poly is None:
        return None
    W = float(max(m.extents[0], m.extents[1]))
    z1 = zcut + 0.01 * H          # 윗몸통과 살짝 겹치게
    parts = [up]
    if kind == 'legs4':
        # 단면의 oriented bbox 4모서리를 안쪽으로 살짝 넣어 다리 배치
        pts = poly - c
        cov = pts.T @ pts
        w, ev = np.linalg.eigh(cov)
        R = ev  # 2x2
        q = pts @ R
        r = 0.06 * W
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = np.array([sx * (q[:, 0].max() - r) if sx > 0 else sx * (abs(q[:, 0].min()) - r),
                                   sy * (q[:, 1].max() - r) if sy > 0 else sy * (abs(q[:, 1].min()) - r)])
                xy = corner @ R.T + c
                parts.append(cyl(r, 0, z1, xy[0], xy[1]))
    elif kind == 'rim8':
        r = 0.03 * W
        n = len(poly)
        idxs = np.linspace(0, n, 8, endpoint=False).astype(int) % n
        for i in idxs:
            xy = c + (poly[i] - c) * 0.92
            parts.append(cyl(r, 0, z1, xy[0], xy[1]))
    elif kind == 'pedestal':
        parts.append(cyl(0.22 * W, 0, z1, c[0], c[1]))
    mm = trimesh.util.concatenate(parts)
    mm.apply_translation([0, 0, -mm.bounds[0][2]])
    return mm


def static_margin(m, band=0.02):
    V = np.asarray(m.vertices); zmin = V[:, 2].min(); H = float(m.extents[2]) + 1e-9
    bot = V[V[:, 2] < zmin + band * H][:, :2]
    if len(bot) < 3:
        return None
    try:
        hull = ConvexHull(bot)
    except Exception:
        return None
    poly = bot[hull.vertices]; c = np.asarray(m.centroid[:2])
    ds = []
    for i in range(len(poly)):
        a, b2 = poly[i], poly[(i + 1) % len(poly)]
        e = b2 - a; L = np.linalg.norm(e) + 1e-12
        ds.append(float(np.dot(c - a, np.array([-e[1], e[0]]) / L)))
    marg = min(ds) if all(d >= 0 for d in ds) else min(d for d in ds if d < 0)
    return marg / (0.5 * max(m.extents[0], m.extents[1]) + 1e-9)


def vhacd_once(m, td, res=80000):
    norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm)
    cid = p.connect(p.DIRECT)
    p.vhacd(norm, vh, f'{td}/l.txt', resolution=res, maxNumVerticesPerCH=64)
    p.disconnect()
    return vh if os.path.exists(vh) else None


def settle_push(vh, m, impulse):
    cid = None
    try:
        cid = p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 480); p.loadURDF('plane.urdf')
        col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
        b = p.createMultiBody(0.2, col, -1, [0, 0, -m.bounds[0][2] + 0.002])
        p.changeDynamics(b, -1, lateralFriction=1.0, linearDamping=0.05, angularDamping=0.15,
                         contactStiffness=8000, contactDamping=400)
        for _ in range(960):
            p.stepSimulation()
        R = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(b)[1])).reshape(3, 3)
        if math.degrees(math.acos(max(-1, min(1, R[2, 2])))) > 35:
            return True
        h = float(m.extents[2]); pos, _ = p.getBasePositionAndOrientation(b)
        p.applyExternalForce(b, -1, [impulse / 0.01, 0, 0],
                             [pos[0], pos[1], pos[2] + h * 0.4], p.WORLD_FRAME)
        for _ in range(480):
            p.stepSimulation()
        R = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(b)[1])).reshape(3, 3)
        return bool(math.degrees(math.acos(max(-1, min(1, R[2, 2])))) > 35)
    except Exception:
        return None
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass
        gc.collect()


def thr_idx(m):
    td = tempfile.mkdtemp(prefix='p2_')
    try:
        vh = vhacd_once(m, td)
        if vh is None:
            return None
        for i, lvl in enumerate(LEVELS):
            t = settle_push(vh, m, lvl)
            if t is None:
                return None
            if t:
                return i
        return NLEV
    finally:
        shutil.rmtree(td, ignore_errors=True)


CANDS = ['raw', 'taper', 'shrink60', 'shrink40', 'flare130', 'legs4', 'rim8', 'pedestal']


def build(m, name):
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    if name == 'raw':
        return m.copy()
    if name == 'taper':
        return taper_heuristic(m)
    if name == 'shrink60':
        return band_scale(m, zcut, 0.6)
    if name == 'shrink40':
        return band_scale(m, zcut, 0.4)
    if name == 'flare130':
        return band_scale(m, zcut, 1.3)
    return structural(m, name)


res = json.load(open(OUTP)) if os.path.exists(OUTP) else {}
names = sorted(n for n in GT if GT[n].get('gt') and GT[n]['gt']['thr_idx'] is not None
               and GT[n].get('B_base') and GT[n]['B_base']['thr_idx'] is not None
               and os.path.exists(f'{BENCH}/{n}/recon/2/mesh.obj'))
print(f'{DS}: {len(names)} objects, {len(res)} already done', flush=True)
for i, n in enumerate(names):
    if n in res and all(c in res[n] for c in CANDS):
        continue
    mB = load_norm(f'{BENCH}/{n}/recon/2/mesh.obj')
    if mB is None:
        continue
    row = res.get(n, {})
    for cname in CANDS:
        if cname in row:
            continue
        try:
            mc = build(mB, cname)
        except Exception:
            mc = None
        if mc is None:
            row[cname] = {'thr_idx': None, 'margin': None, 'built': False}
            continue
        row[cname] = {'thr_idx': thr_idx(mc), 'margin': static_margin(mc), 'built': True}
    res[n] = row
    json.dump(res, open(OUTP, 'w'))
    print(f'{i + 1}/{len(names)} {n}', flush=True)
print(f'DONE_P2_SAMPLE_{DS.upper()}', flush=True)
