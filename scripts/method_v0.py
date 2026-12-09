#!/usr/bin/env python3
"""01 P2 method v0: 가려진 받침의 flat-cut 편향 교정 (post-hoc support correction).
대상: B(받침가림) recon — 잘못 넓어진/평평한 바닥.
두 변형:
  (a) heuristic taper (배포형, GT 불필요): 가림 경계 위쪽 단면적 기울기를 아래로 외삽해
      hidden band의 xy를 z-비례로 스케일 (flat-cut을 원래 측벽 경사로 되돌림).
  (b) oracle margin-match (상한선): band xy 균일 스케일 s∈[0.3..1.3] 중 |margin-margin_GT| 최소.
평가: margin over-stable + push-threshold mismatch, B/B+taper/B+oracle 비교 (GT 기준).
결과: runs/method_v0.json"""
import os, json, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
from scipy.spatial import ConvexHull

ROOT = '/ssd/shpark/01_sim-occ'
BENCH = f'{ROOT}/runs/gso_bench'
LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NLEV = len(LEVELS)
BASE_FRAC = 0.25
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


def hull_area_at(m, z, dz=0.008):
    V = np.asarray(m.vertices)
    sl = V[(V[:, 2] > z - dz) & (V[:, 2] < z + dz)][:, :2]
    if len(sl) < 3:
        return None, None
    try:
        h = ConvexHull(sl)
        return float(h.volume), sl.mean(0)
    except Exception:
        return None, None


def band_scale(m, zcut, fb):
    """z<zcut 영역 xy를 z에 비례해 스케일(경계 1 -> 바닥 fb). 경계 단면 중심 기준."""
    mm = m.copy(); V = np.asarray(mm.vertices).copy()
    _, c = hull_area_at(mm, zcut)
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
    """경계 위 두 높이의 단면 '폭'(sqrt area) 기울기를 아래로 외삽 -> fb 산출."""
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    a1, _ = hull_area_at(m, zcut + 0.06 * H)
    a2, _ = hull_area_at(m, zcut + 0.16 * H)
    ac, _ = hull_area_at(m, zcut)
    if a1 is None or a2 is None or ac is None or a1 <= 0:
        return m.copy(), 1.0
    w1, w2, wc = math.sqrt(a1), math.sqrt(a2), math.sqrt(max(ac, 1e-12))
    slope = (w1 - w2) / (0.10 * H)          # 위로 갈수록 넓어지면 +
    w_bottom_pred = w1 - slope * (zcut + 0.06 * H)   # z=0 예측 폭
    fb = float(np.clip(w_bottom_pred / max(wc, 1e-9), 0.3, 1.2))
    return band_scale(m, zcut, fb), fb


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


def oracle_match(m, gt_margin):
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    best = (None, 1e9, 1.0)
    for s in np.arange(0.3, 1.31, 0.1):
        mm = band_scale(m, zcut, float(s))
        mg = static_margin(mm)
        if mg is None:
            continue
        d = abs(mg - gt_margin)
        if d < best[1]:
            best = (mm, d, float(s))
    return (best[0] if best[0] is not None else m.copy()), best[2]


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
    td = tempfile.mkdtemp(prefix='mv_')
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


names = sorted(n for n in GT if GT[n].get('gt') and GT[n]['gt']['thr_idx'] is not None
               and GT[n].get('B_base') and GT[n]['B_base']['thr_idx'] is not None
               and os.path.exists(f'{BENCH}/{n}/recon/2/mesh.obj'))
print(f'{len(names)} objects', flush=True)
res = {}
for i, n in enumerate(names):
    mB = load_norm(f'{BENCH}/{n}/recon/2/mesh.obj')
    if mB is None:
        continue
    gtm = GT[n]['gt'].get('margin')
    mt, fb = taper_heuristic(mB)
    row = {'fb': round(fb, 2), 'taper': {'thr_idx': thr_idx(mt), 'margin': static_margin(mt)}}
    if gtm is not None:
        mo, s = oracle_match(mB, gtm)
        row['oracle_s'] = s
        row['oracle'] = {'thr_idx': thr_idx(mo), 'margin': static_margin(mo)}
    res[n] = row
    if i % 10 == 0:
        json.dump(res, open(f'{ROOT}/runs/method_v0_partial.json', 'w'))
        print(f'{i}/{len(names)}', flush=True)

agg = {}
for t in ['taper', 'oracle']:
    rows = [(n, r[t]) for n, r in res.items() if r.get(t) and r[t]['thr_idx'] is not None]
    mm = [abs(r['thr_idx'] - GT[n]['gt']['thr_idx']) for n, r in rows]
    ov = [r['margin'] is not None and GT[n]['gt'].get('margin') is not None
          and r['margin'] > GT[n]['gt']['margin'] + 0.05 for n, r in rows]
    agg[t] = {'n': len(rows), 'mean_thr_mismatch': round(float(np.mean(mm)), 2) if mm else None,
              'over_stable_margin_pct': round(100 * sum(ov) / len(ov), 1) if ov else None}
json.dump({'aggregate': agg, 'per_object': res}, open(f'{ROOT}/runs/method_v0.json', 'w'), indent=1)
if os.path.exists(f'{ROOT}/runs/method_v0_partial.json'):
    os.remove(f'{ROOT}/runs/method_v0_partial.json')
print('=== METHOD V0 ===', json.dumps(agg, indent=1), flush=True)
print('DONE_METHOD_V0', flush=True)
