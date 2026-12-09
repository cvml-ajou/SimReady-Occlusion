#!/usr/bin/env python3
"""01 전용. precarious(GT margin 하위 1/3, n=30) 물체에 확장 push [0.4..12.8]로
GT/A/B threshold 재측정 -> GT 포화 해소 후 under-stable 레짐 검증.
결과: runs/gso_precarious_eval.json"""
import os, json, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data

ROOT = '/ssd/shpark/01_sim-occ'
BENCH = f'{ROOT}/runs/gso_bench'
LEVELS = [0.4, 0.8, 1.6, 3.2, 6.4, 12.8]
NLEV = len(LEVELS)
EV = json.load(open(f'{ROOT}/runs/gso_eval.json'))['per_object']
valid = {n: r for n, r in EV.items() if all(r.get(t) and r[t]['thr_idx'] is not None for t in ['gt', 'orig', 'A_top', 'B_base'])}
gm = {n: r['gt']['margin'] for n, r in valid.items() if r['gt'].get('margin') is not None}
thr33 = float(np.percentile(list(gm.values()), 33))
PREC = sorted(n for n, v in gm.items() if v <= thr33)
print(f'precarious n={len(PREC)}', flush=True)


def load_norm(path, mf=120000):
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


def thr_idx(path):
    m = load_norm(path)
    td = tempfile.mkdtemp(prefix='pp_')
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


res = {}
for i, n in enumerate(PREC):
    res[n] = {'gt': thr_idx(f'{BENCH}/{n}/gt.obj'), 'A_top': thr_idx(f'{BENCH}/{n}/recon/1/mesh.obj'),
              'B_base': thr_idx(f'{BENCH}/{n}/recon/2/mesh.obj')}
    print(f"[{i + 1}/{len(PREC)}] {n[:30]}: gt={res[n]['gt']} A={res[n]['A_top']} B={res[n]['B_base']}", flush=True)

v = {n: r for n, r in res.items() if all(r[t] is not None for t in ['gt', 'A_top', 'B_base'])}
gt_sat = sum(1 for r in v.values() if r['gt'] >= NLEV)
agg = {'n': len(v), 'gt_saturated': gt_sat,
       'under_B': sum(1 for r in v.values() if r['B_base'] < r['gt']),
       'under_A': sum(1 for r in v.values() if r['A_top'] < r['gt']),
       'over_B': sum(1 for r in v.values() if r['gt'] < NLEV and r['B_base'] >= NLEV),
       'over_A': sum(1 for r in v.values() if r['gt'] < NLEV and r['A_top'] >= NLEV),
       'mean_mm_B': round(float(np.mean([abs(r['B_base'] - r['gt']) for r in v.values()])), 2),
       'mean_mm_A': round(float(np.mean([abs(r['A_top'] - r['gt']) for r in v.values()])), 2)}
json.dump({'aggregate': agg, 'levels': LEVELS, 'per_object': res},
          open(f'{ROOT}/runs/gso_precarious_eval.json', 'w'), indent=1)
print('=== PRECARIOUS STRONG-PUSH ===', json.dumps(agg), flush=True)
print('DONE_PREC', flush=True)
