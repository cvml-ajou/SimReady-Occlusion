#!/usr/bin/env python3
"""01 E1/E3 전용. GSO 벤치마크 물리 평가: GT vs orig/A_top/B_base 재구성.
프로토콜: settle(960@1/480) 후 측면 impulse 단계 [0.05..1.6] -> push-topple threshold.
V-HACD(80k) 사용(단일 convex hull 함정 회피), mesh당 1회 decompose 캐시.
메트릭:
  - threshold index mismatch |idx(recon)-idx(GT)| (inf=len(levels))
  - over-stable flip: GT는 넘어지는데 recon은 최대 push에도 안 넘어짐
  - under-stable: recon이 GT보다 약한 push에 넘어짐
  - 정적 COM-margin (무시뮬 보조)
집계: A vs B mismatch 부호검정(binomial), orig=재구성 오류 바닥선.
결과: runs/gso_eval.json"""
import os, json, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
from scipy.spatial import ConvexHull
from scipy.stats import binomtest

ROOT = '/ssd/shpark/01_sim-occ'
import sys
BENCH = f'{ROOT}/runs/{sys.argv[1]}'
LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NLEV = len(LEVELS)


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


def vhacd_cache(m, td, res=80000):
    norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm)
    cid = p.connect(p.DIRECT)
    p.vhacd(norm, vh, f'{td}/l.txt', resolution=res, maxNumVerticesPerCH=64)
    p.disconnect()
    return vh if os.path.exists(vh) else None


def settle_push(vh, m, impulse):
    """settle 후 impulse. return (toppled, settled_tilt_deg)."""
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
        tilt0 = math.degrees(math.acos(max(-1, min(1, R[2, 2]))))
        if tilt0 > 35:
            return True, tilt0   # settle만으로 넘어짐 = 모든 push에 topple로 처리
        h = float(m.extents[2]); pos, _ = p.getBasePositionAndOrientation(b)
        p.applyExternalForce(b, -1, [impulse / 0.01, 0, 0],
                             [pos[0], pos[1], pos[2] + h * 0.4], p.WORLD_FRAME)
        for _ in range(480):
            p.stepSimulation()
        R = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(b)[1])).reshape(3, 3)
        return bool(math.degrees(math.acos(max(-1, min(1, R[2, 2])))) > 35), tilt0
    except Exception:
        return None, None
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass
        gc.collect()


def threshold_idx(m):
    """push-topple threshold의 level index (0..NLEV-1), 안 넘어지면 NLEV. settle 실패=None."""
    td = tempfile.mkdtemp(prefix='ge_')
    try:
        vh = vhacd_cache(m, td)
        if vh is None:
            return None, None
        for i, lvl in enumerate(LEVELS):
            t, tilt0 = settle_push(vh, m, lvl)
            if t is None:
                return None, None
            if t:
                return i, tilt0
        return NLEV, tilt0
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


names = sorted(d for d in os.listdir(BENCH)
               if os.path.exists(f'{BENCH}/{d}/recon/2/mesh.obj') and os.path.exists(f'{BENCH}/{d}/gt.obj'))
print(f'{len(names)} objects to eval', flush=True)
res = {}
for i, n in enumerate(names):
    row = {}
    for tag, pth in [('gt', f'{BENCH}/{n}/gt.obj'), ('orig', f'{BENCH}/{n}/recon/0/mesh.obj'),
                     ('A_top', f'{BENCH}/{n}/recon/1/mesh.obj'), ('B_base', f'{BENCH}/{n}/recon/2/mesh.obj')]:
        m = load_norm(pth)
        if m is None:
            row[tag] = None; continue
        idx, tilt0 = threshold_idx(m)
        row[tag] = {'thr_idx': idx, 'settle_tilt': round(tilt0, 1) if tilt0 is not None else None,
                    'margin': static_margin(m)}
    res[n] = row
    json.dump(res, open(f'{ROOT}/runs/' + sys.argv[1] + '_partial.json', 'w'))
    print(f'[{i + 1}/{len(names)}] {n}: ' + ' '.join(
        f"{t}={row[t]['thr_idx'] if row.get(t) else 'x'}" for t in ['gt', 'orig', 'A_top', 'B_base']), flush=True)

# ---------- 집계 ----------
valid = {n: r for n, r in res.items()
         if all(r.get(t) and r[t]['thr_idx'] is not None for t in ['gt', 'orig', 'A_top', 'B_base'])}


def mism(r, t):
    return abs(r[t]['thr_idx'] - r['gt']['thr_idx'])


def over(r, t):
    return r['gt']['thr_idx'] < NLEV and r[t]['thr_idx'] >= NLEV


def under(r, t):
    return r[t]['thr_idx'] < r['gt']['thr_idx']


agg = {'n_valid': len(valid)}
for t in ['orig', 'A_top', 'B_base']:
    ms = [mism(r, t) for r in valid.values()]
    agg[t] = {'mean_mismatch': round(float(np.mean(ms)), 2),
              'over_stable': sum(over(r, t) for r in valid.values()),
              'under_stable': sum(under(r, t) for r in valid.values())}
diff = [(mism(r, 'B_base'), mism(r, 'A_top')) for r in valid.values()]
b_worse = sum(1 for b, a in diff if b > a); a_worse = sum(1 for b, a in diff if a > b)
agg['sign_test'] = {'B_worse': b_worse, 'A_worse': a_worse, 'tie': len(diff) - b_worse - a_worse,
                    'p_binom': round(binomtest(b_worse, b_worse + a_worse, 0.5, alternative='greater').pvalue, 4)
                    if (b_worse + a_worse) > 0 else None}
json.dump({'aggregate': agg, 'per_object': res}, open(f'{ROOT}/runs/' + sys.argv[1].replace('_bench','') + '_eval.json', 'w'), indent=1)
if os.path.exists(f'{ROOT}/runs/' + sys.argv[1] + '_partial.json'):
    os.remove(f'{ROOT}/runs/' + sys.argv[1] + '_partial.json')
print('=== GSO EVAL ===', json.dumps(agg, indent=1), flush=True)
print('DONE_GSO_EVAL', flush=True)
