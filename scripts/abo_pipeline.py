#!/usr/bin/env python3
"""01 전용. ABO(가구 GLB) GT 파이프라인 (legged_pipeline.py 복제):
 (1) GLB -> z-up 변환 -> standable 큐레이션 -> gt.obj + 정면 렌더 input.png
 (2) matched A/B 가림 합성 (make_occluded_inputs.py)
 (3) TripoSR 일괄 recon (GPU0)
출력: runs/abo_bench/{cat}_{uid8}/..  (gt.obj, input.png, inputs/, recon/{0,1,2})"""
import os, sys, json, math, gc, glob, subprocess, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
import imageio.v2 as imageio

ROOT = '/ssd/shpark/01_sim-occ'
PY = '/home/psh/.conda/envs/sim-occ/bin/python'
SRC = f'{ROOT}/runs/abo'
OUT = f'{ROOT}/runs/abo_bench'
os.makedirs(OUT, exist_ok=True)
META = json.load(open(f'{ROOT}/runs/abo_meta.json'))
XP90 = trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])   # glTF y-up -> z-up


def load_glb_zup(pth, mf=120000):
    m = trimesh.load(pth, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if len(m.faces) > mf:
        try:
            import fast_simplification as fs
            v, f = fs.simplify(np.asarray(m.vertices), np.asarray(m.faces), target_reduction=1 - mf / len(m.faces))
            m = trimesh.Trimesh(v, f, process=False)
        except Exception:
            pass
    m.apply_transform(XP90)
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def settle_tilt(m, res=60000):
    td = tempfile.mkdtemp(prefix='ab_'); norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm); cid = None
    try:
        cid = p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.vhacd(norm, vh, f'{td}/l.txt', resolution=res, maxNumVerticesPerCH=48)
        if not os.path.exists(vh):
            return None
        p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 480); p.loadURDF('plane.urdf')
        col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
        b = p.createMultiBody(0.2, col, -1, [0, 0, -m.bounds[0][2] + 0.002])
        p.changeDynamics(b, -1, lateralFriction=1.0, linearDamping=0.12, angularDamping=0.45,
                         contactStiffness=8000, contactDamping=400)
        for _ in range(1440):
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


def render_front(glb_path, m_norm):
    """glb를 scene 그대로 obj+mtl로 export해 텍스처 렌더 시도, 실패 시 회색."""
    td = tempfile.mkdtemp(prefix='ar_'); cid = None
    try:
        objp = f'{td}/model.obj'
        try:
            sc = trimesh.load(glb_path)
            sc.export(objp)
        except Exception:
            m_norm.export(objp)
        cid = p.connect(p.DIRECT)
        vs = p.createVisualShape(p.GEOM_MESH, fileName=objp)
        p.createMultiBody(0, -1, vs, [0, 0, 0])
        mm = trimesh.load(objp, force='mesh')
        if isinstance(mm, trimesh.Scene):
            mm = trimesh.util.concatenate(tuple(mm.geometry.values()))
        c = mm.bounds.mean(axis=0); ext = float(max(mm.extents))
        # glb 원본은 y-up이므로 카메라 up축 옵션 1(y-up) 사용, 고도 0
        v = p.computeViewMatrixFromYawPitchRoll(c.tolist(), ext * 1.9, 0, 0, 0, 1)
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
        shutil.rmtree(td, ignore_errors=True)


# ---- (1) 큐레이션 + 렌더 ----
report = {}
kept = []
for g in sorted(glob.glob(f'{SRC}/*.glb')):
    uid = os.path.splitext(os.path.basename(g))[0]
    name = f"{META.get(uid, 'obj')}_{uid[:8]}"
    d = f'{OUT}/{name}'
    if os.path.exists(f'{d}/input.png'):
        kept.append(name); continue
    try:
        m = load_glb_zup(g)
        t = settle_tilt(m)
        ok = t is not None and t < 10.0
        report[name] = {'tilt': round(t, 1) if t is not None else None, 'kept': bool(ok)}
        if not ok:
            continue
        os.makedirs(d, exist_ok=True)
        m.export(f'{d}/gt.obj')
        imageio.imwrite(f'{d}/input.png', render_front(g, m))
        kept.append(name)
    except Exception as e:
        report[name] = {'error': repr(e)[:60]}
    print(f'cur {name} {report.get(name)}', flush=True)
json.dump(report, open(f'{ROOT}/runs/abo_curation.json', 'w'), indent=1)
print(f'CURATED kept={len(kept)}', flush=True)

# ---- (2) A/B 합성 ----
todo = []
for n in kept:
    d = f'{OUT}/{n}'
    if not os.path.exists(f'{d}/inputs/B_base_occluded.png'):
        r = subprocess.run([PY, f'{ROOT}/scripts/make_occluded_inputs.py',
                            '--image', f'{d}/input.png', '--out', f'{d}/inputs', '--base_frac', '0.25'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f'OCC-FAIL {n}', flush=True); continue
    todo.append(n)
print(f'inputs ready: {len(todo)}', flush=True)

# ---- (3) TripoSR 일괄 recon ----
imgs, mapping = [], {}
for n in todo:
    d = f'{OUT}/{n}/inputs'
    for j, f in enumerate(['orig_cutout.png', 'A_top_occluded.png', 'B_base_occluded.png']):
        mapping[str(len(imgs))] = {'name': n, 'cond': j}
        imgs.append(f'{d}/{f}')
outdir = f'{OUT}/_recon_flat'
need = [i for i in range(len(imgs)) if not os.path.exists(f'{outdir}/{i}/mesh.obj')]
if need:
    r = subprocess.run([PY, f'{ROOT}/TripoSR/run.py', *imgs, '--output-dir', outdir,
                        '--model-save-format', 'obj'], capture_output=True, text=True)
    print('triposr rc=', r.returncode, flush=True)
    if r.returncode != 0:
        print(r.stderr[-300:], flush=True); sys.exit(1)
done = 0
for idx, info in mapping.items():
    src = f'{outdir}/{idx}/mesh.obj'
    if not os.path.exists(src):
        continue
    dd = f"{OUT}/{info['name']}/recon/{info['cond']}"
    os.makedirs(dd, exist_ok=True)
    if not os.path.exists(f'{dd}/mesh.obj'):
        shutil.copy(src, f'{dd}/mesh.obj')
    done += 1
print(f'DONE_ABO_PIPELINE meshes={done}', flush=True)
