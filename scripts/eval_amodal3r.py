#!/usr/bin/env python3
"""01 전용. Amodal3R baseline 물리 평가: recon_amodal3r/{1=A,2=B} vs GT.
동일 프로토콜(V-HACD 80k, push [0.05..1.6], margin). TripoSR 결과(gso_eval.json)와 비교.
질문: 시각적 amodal 복원이 '물리적' support도 복원하는가?
결과: runs/amodal3r_eval.json"""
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


def thr_and_margin(path):
    m = load_norm(path)
    if m is None:
        return None, None
    td = tempfile.mkdtemp(prefix='am_')
    try:
        vh = vhacd_once(m, td)
        if vh is None:
            return None, None
        idx = NLEV
        for i, lvl in enumerate(LEVELS):
            t = settle_push(vh, m, lvl)
            if t is None:
                return None, None
            if t:
                idx = i; break
        V = np.asarray(m.vertices); zmin = V[:, 2].min(); H = float(m.extents[2]) + 1e-9
        bot = V[V[:, 2] < zmin + 0.02 * H][:, :2]
        marg = None
        if len(bot) >= 3:
            try:
                hull = ConvexHull(bot); poly = bot[hull.vertices]; c = np.asarray(m.centroid[:2])
                ds = []
                for i2 in range(len(poly)):
                    a, b2 = poly[i2], poly[(i2 + 1) % len(poly)]
                    e = b2 - a; L = np.linalg.norm(e) + 1e-12
                    ds.append(float(np.dot(c - a, np.array([-e[1], e[0]]) / L)))
                marg = (min(ds) if all(d >= 0 for d in ds) else min(d for d in ds if d < 0)) / (0.5 * max(m.extents[0], m.extents[1]) + 1e-9)
            except Exception:
                pass
        return idx, marg
    finally:
        shutil.rmtree(td, ignore_errors=True)


names = sorted(d for d in os.listdir(BENCH) if os.path.exists(f'{BENCH}/{d}/recon_amodal3r/2/mesh.obj')
               and GT.get(d) and GT[d].get('gt') and GT[d]['gt']['thr_idx'] is not None)
print(f'{len(names)} objects', flush=True)
res = {}
for i, n in enumerate(names):
    ai, am = thr_and_margin(f'{BENCH}/{n}/recon_amodal3r/1/mesh.obj')
    bi, bm = thr_and_margin(f'{BENCH}/{n}/recon_amodal3r/2/mesh.obj')
    res[n] = {'A_top': {'thr_idx': ai, 'margin': am}, 'B_base': {'thr_idx': bi, 'margin': bm}}
    if i % 10 == 0:
        json.dump(res, open(f'{ROOT}/runs/amodal3r_partial.json', 'w'))
        print(f'{i}/{len(names)}', flush=True)

agg = {}
for t in ['A_top', 'B_base']:
    rows = [(n, r[t]) for n, r in res.items() if r[t]['thr_idx'] is not None]
    mm = [abs(r['thr_idx'] - GT[n]['gt']['thr_idx']) for n, r in rows]
    ov = [r['margin'] is not None and GT[n]['gt'].get('margin') is not None
          and r['margin'] > GT[n]['gt']['margin'] + 0.05 for n, r in rows]
    un = [r['thr_idx'] < GT[n]['gt']['thr_idx'] for n, r in rows]
    agg[t] = {'n': len(rows), 'mean_thr_mismatch': round(float(np.mean(mm)), 2) if mm else None,
              'over_stable_margin_pct': round(100 * sum(ov) / len(ov), 1) if ov else None,
              'under_stable_pct': round(100 * sum(un) / len(un), 1) if un else None}
json.dump({'aggregate': agg, 'per_object': res}, open(f'{ROOT}/runs/amodal3r_eval.json', 'w'), indent=1)
if os.path.exists(f'{ROOT}/runs/amodal3r_partial.json'):
    os.remove(f'{ROOT}/runs/amodal3r_partial.json')
print('=== AMODAL3R EVAL ===', json.dumps(agg, indent=1), flush=True)
print('DONE_AMODAL3R_EVAL', flush=True)
