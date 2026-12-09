#!/usr/bin/env python3
"""01 E1 전용. GSO 준비: (1) 큐레이션 - GT mesh가 똑바로 서는 물체만 채택(drop test),
(2) 채택 물체를 정면(elevation 0°) 텍스처 렌더 -> orig 입력 이미지.
elevation 0 고정 = view-tilt 원천 차단(핵심 통제). GSO는 z-up (검증됨).
출력: runs/gso_bench/{name}/gt.obj(정규화 GT), input.png(정면 렌더), runs/gso_curation.json"""
import os, json, math, gc, glob, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
import imageio.v2 as imageio

ROOT = '/ssd/shpark/01_sim-occ'
SRC = f'{ROOT}/runs/gso'
OUT = f'{ROOT}/runs/gso_bench'
os.makedirs(OUT, exist_ok=True)


def load_norm(path, mf=120000):
    m = trimesh.load(path, force='mesh', process=False)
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


def settle_tilt(m, res=60000):
    """drop 후 최종 기울기(도). 작으면 standable."""
    td = tempfile.mkdtemp(prefix='gc_'); norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm); cid = None
    try:
        cid = p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.vhacd(norm, vh, f'{td}/l.txt', resolution=res, maxNumVerticesPerCH=48)
        if not os.path.exists(vh):
            return None
        p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 480); p.loadURDF('plane.urdf')
        col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
        b = p.createMultiBody(0.2, col, -1, [0, 0, -m.bounds[0][2] + 0.002])
        p.changeDynamics(b, -1, lateralFriction=1.0, linearDamping=0.05, angularDamping=0.15,
                         contactStiffness=8000, contactDamping=400)
        for _ in range(960):
            p.stepSimulation()
        R = np.array(p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(b)[1])).reshape(3, 3)
        return math.degrees(math.acos(max(-1, min(1, R[2, 2]))))
    except Exception:
        return None
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass
        shutil.rmtree(td, ignore_errors=True); gc.collect()


def render_front(objdir, m):
    """텍스처 정면 렌더 (elevation 0). pybullet visual shape가 mtl/texture 자동 로드."""
    cid = None
    try:
        cid = p.connect(p.DIRECT)
        vs = p.createVisualShape(p.GEOM_MESH, fileName=f'{objdir}/model.obj',
                                 meshScale=[1, 1, 1])
        b = p.createMultiBody(0, -1, vs, [0, 0, 0])
        # 원본 스케일 그대로 두고 카메라를 물체 크기에 맞춤
        mm = trimesh.load(f'{objdir}/model.obj', force='mesh', process=False)
        if isinstance(mm, trimesh.Scene):
            mm = trimesh.util.concatenate(tuple(mm.geometry.values()))
        c = mm.bounds.mean(axis=0); ext = float(max(mm.extents))
        v = p.computeViewMatrixFromYawPitchRoll(c.tolist(), ext * 1.9, 0, 0, 0, 2)   # pitch 0 = elevation 0
        pr = p.computeProjectionMatrixFOV(40, 1.0, ext * 0.05, ext * 10)
        img = np.reshape(p.getCameraImage(512, 512, v, pr, renderer=p.ER_TINY_RENDERER)[2],
                         (512, 512, 4))[:, :, :3].astype(np.uint8)
        return img
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass


models = sorted(d for d in os.listdir(SRC) if os.path.exists(f'{SRC}/{d}/model.obj'))
report = {}
kept = 0
for i, name in enumerate(models):
    try:
        m = load_norm(f'{SRC}/{name}/model.obj')
        fp = None
        V = np.asarray(m.vertices)
        band = V[V[:, 2] < 0.04 * m.extents[2]][:, :2]
        if len(band) >= 3:
            from scipy.spatial import ConvexHull
            try:
                fp = float(ConvexHull(band).volume / (ConvexHull(V[:, :2]).volume + 1e-9))
            except Exception:
                fp = None
        tilt = settle_tilt(m)
        ok = tilt is not None and tilt < 10.0
        report[name] = {'settle_tilt': round(tilt, 1) if tilt is not None else None,
                        'footprint_ratio': round(fp, 3) if fp else None, 'kept': bool(ok)}
        if ok:
            d = f'{OUT}/{name}'; os.makedirs(d, exist_ok=True)
            m.export(f'{d}/gt.obj')
            img = render_front(f'{SRC}/{name}', m)
            imageio.imwrite(f'{d}/input.png', img)
            kept += 1
        if i % 10 == 0:
            print(f'{i}/{len(models)} kept={kept}', flush=True)
            json.dump(report, open(f'{ROOT}/runs/gso_curation.json', 'w'), indent=1)
    except Exception as e:
        report[name] = {'error': repr(e)[:80]}
json.dump(report, open(f'{ROOT}/runs/gso_curation.json', 'w'), indent=1)
print(f'DONE_PREP_GSO kept={kept}/{len(models)}', flush=True)
