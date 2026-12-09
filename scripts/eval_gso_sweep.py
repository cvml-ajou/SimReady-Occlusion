#!/usr/bin/env python3
"""01 E2 전용. severity sweep 평가: base_frac {0.10, 0.40}의 A/B recon을
E1과 동일 프로토콜로 평가 (GT threshold/margin은 runs/gso_eval.json 재사용).
산출: 가림 강도별 over-stable rate / mismatch -> dose-response.
결과: runs/gso_sweep_eval.json"""
import os, json, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
from scipy.spatial import ConvexHull

ROOT = '/ssd/shpark/01_sim-occ'
BENCH = f'{ROOT}/runs/gso_bench'
LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NLEV = len(LEVELS)
GT = json.load(open(f'{ROOT}/runs/gso_eval.json'))['per_object']


def load_norm(path, mf=120000):
    if not os.path.exists(path) or os.path.getsize(path) > 80 * 1024 * 1024:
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


def threshold_idx(m):
    td = tempfile.mkdtemp(prefix='gs_')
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
    dists = []
    for i in range(len(poly)):
        a, b2 = poly[i], poly[(i + 1) % len(poly)]
        e = b2 - a; L = np.linalg.norm(e) + 1e-12
        nor = np.array([-e[1], e[0]]) / L
        dists.append(float(np.dot(c - a, nor)))
    marg = min(dists) if all(d >= 0 for d in dists) else min(d for d in dists if d < 0)
    return marg / (0.5 * max(m.extents[0], m.extents[1]) + 1e-9)


names = sorted(n for n in GT if GT[n].get('gt') and GT[n]['gt'].get('thr_idx') is not None
               and os.path.exists(f'{BENCH}/{n}/recon_f040/2/mesh.obj'))
print(f'{len(names)} objects', flush=True)
res = {}
for i, n in enumerate(names):
    row = {}
    for frac in ['010', '040']:
        for j, cond in [(1, 'A_top'), (2, 'B_base')]:
            m = load_norm(f'{BENCH}/{n}/recon_f{frac}/{j}/mesh.obj')
            if m is None:
                row[f'{cond}_f{frac}'] = None; continue
            row[f'{cond}_f{frac}'] = {'thr_idx': threshold_idx(m), 'margin': static_margin(m)}
    res[n] = row
    if i % 10 == 0:
        json.dump(res, open(f'{ROOT}/runs/gso_sweep_partial.json', 'w'))
        print(f'{i}/{len(names)}', flush=True)

# 집계: frac별 (0.25는 E1 결과에서)
agg = {}
for frac, src in [('010', res), ('040', res)]:
    for cond in ['A_top', 'B_base']:
        key = f'{cond}_f{frac}'
        rows = [(n, r[key]) for n, r in src.items() if r.get(key) and r[key]['thr_idx'] is not None]
        mm = [abs(r['thr_idx'] - GT[n]['gt']['thr_idx']) for n, r in rows]
        ov = [r['margin'] is not None and GT[n]['gt'].get('margin') is not None
              and r['margin'] > GT[n]['gt']['margin'] + 0.05 for n, r in rows]
        agg[key] = {'n': len(rows), 'mean_thr_mismatch': round(float(np.mean(mm)), 2) if mm else None,
                    'over_stable_margin_pct': round(100 * sum(ov) / len(ov), 1) if ov else None}
json.dump({'aggregate': agg, 'per_object': res}, open(f'{ROOT}/runs/gso_sweep_eval.json', 'w'), indent=1)
if os.path.exists(f'{ROOT}/runs/gso_sweep_partial.json'):
    os.remove(f'{ROOT}/runs/gso_sweep_partial.json')
print('=== SWEEP EVAL ===', json.dumps(agg, indent=1), flush=True)
print('DONE_SWEEP_EVAL', flush=True)
