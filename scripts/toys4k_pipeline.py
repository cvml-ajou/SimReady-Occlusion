#!/usr/bin/env python3
"""01 전용. Toys4K(동물/캐릭터 ply) GT 파이프라인 v2 (per-object 회전 선택):
 (1) ply마다 후보 회전 {identity, x+90, x-90, x180, y+90, y-90} 전수 평가:
     정규화(center/scale/바닥) -> settle test. tilt<10 인 후보 중
     정규화 후 z-extent(높이)가 최대인 후보 채택 (엎드림 방지 휴리스틱:
     서 있는 동물이 엎드린 자세보다 높다). stable 후보 없으면 탈락.
     후보별 tilt/height 전부 runs/toys4k_curation.json 기록.
 (2) 채택 자세로 gt.obj + 정면 렌더 input.png + temp/toys4k_orient_check.png 몽타주
 (3) matched A/B 가림 합성 (make_occluded_inputs.py)
 (4) TripoSR 일괄 recon (GPU0)
출력: runs/toys4k_bench/{cat}_{idx}/..  (gt.obj, input.png, inputs/, recon/{0,1,2})"""
import os, sys, json, math, gc, glob, subprocess, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
import imageio.v2 as imageio
from multiprocessing import Pool

ROOT = '/ssd/shpark/01_sim-occ'
PY = '/home/psh/.conda/envs/sim-occ/bin/python'
SRC = f'{ROOT}/runs/toys4k'
OUT = f'{ROOT}/runs/toys4k_bench'
os.makedirs(OUT, exist_ok=True)

_rm = trimesh.transformations.rotation_matrix
ROTS = {
    'identity': None,
    'x+90': _rm(math.pi / 2, [1, 0, 0]),
    'x-90': _rm(-math.pi / 2, [1, 0, 0]),
    'x180': _rm(math.pi, [1, 0, 0]),
    'y+90': _rm(math.pi / 2, [0, 1, 0]),
    'y-90': _rm(-math.pi / 2, [0, 1, 0]),
}
ROT_ORDER = ['identity', 'x+90', 'x-90', 'x180', 'y+90', 'y-90']


def bare(m):
    """재질/텍스처 제거한 지오메트리만 (mtl이 검정 렌더 유발 방지)."""
    return trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)


def load_zup(pth, rotname, mf=120000):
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
    R = ROTS[rotname]
    if R is not None:
        m.apply_transform(R)
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def settle_tilt(m, res=60000):
    td = tempfile.mkdtemp(prefix='ty_'); norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm); cid = None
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


def render_front(m_norm):
    """정규화된 z-up mesh를 회색으로 정면 렌더 (ply는 텍스처 없음)."""
    td = tempfile.mkdtemp(prefix='tr_'); cid = None
    try:
        objp = f'{td}/model.obj'
        bare(m_norm).export(objp)
        cid = p.connect(p.DIRECT)
        vs = p.createVisualShape(p.GEOM_MESH, fileName=objp, rgbaColor=[0.62, 0.62, 0.66, 1])
        p.createMultiBody(0, -1, vs, [0, 0, 0])
        c = m_norm.bounds.mean(axis=0); ext = float(max(m_norm.extents))
        # z-up 정규화 mesh이므로 up축 옵션 2(z-up), 고도 0
        v = p.computeViewMatrixFromYawPitchRoll(c.tolist(), ext * 1.9, 0, 0, 0, 2)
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


def eval_cand(job):
    """워커: (ply경로, 이름, rot이름) -> (이름, rot이름, tilt, 정규화 후 z높이)"""
    g, n, rotname = job
    try:
        m = load_zup(g, rotname)
        h = float(m.extents[2])
        t = settle_tilt(m)
        return (n, rotname, None if t is None else round(t, 2), round(h, 4))
    except Exception:
        return (n, rotname, None, None)


def main():
    plys = sorted(glob.glob(f'{SRC}/*.ply'))
    names = {g: os.path.splitext(os.path.basename(g))[0] for g in plys}

    # ---- (1) per-object 후보 회전 평가 ----
    state_f = f'{ROOT}/runs/toys4k_curation.json'
    state = {}
    if os.path.exists(state_f):
        try:
            s = json.load(open(state_f))
            if s.get('mode') == 'per-object-rot-v2':
                state = s
        except Exception:
            pass
    objects = state.get('objects', {})

    jobs = [(g, names[g], r) for g in plys for r in ROT_ORDER
            if names[g] not in objects or r not in objects.get(names[g], {}).get('cands', {})]
    if jobs:
        with Pool(6) as pool:
            for n, rotname, t, h in pool.imap_unordered(eval_cand, jobs):
                o = objects.setdefault(n, {'cands': {}})
                o['cands'][rotname] = {'tilt': t, 'h': h}
                print(f'eval {n} {rotname} tilt={t} h={h}', flush=True)
    # 선택: stable(tilt<10) 중 최고 높이
    sel_count = {}
    for n, o in objects.items():
        stable = [(r, c) for r, c in o['cands'].items()
                  if c['tilt'] is not None and c['tilt'] < 10.0 and c['h'] is not None]
        o['chosen'] = max(stable, key=lambda rc: rc[1]['h'])[0] if stable else None
        if o['chosen']:
            sel_count[o['chosen']] = sel_count.get(o['chosen'], 0) + 1
    state = {'mode': 'per-object-rot-v2', 'objects': objects, 'chosen_dist': sel_count}
    json.dump(state, open(state_f, 'w'), indent=1)
    print(f'SELECTED dist={sel_count}', flush=True)

    # ---- (2) export + 정면 렌더 + 몽타주 ----
    kept = []
    for g in plys:
        n = names[g]
        o = objects.get(n, {})
        if not o.get('chosen'):
            continue
        d = f'{OUT}/{n}'
        try:
            if not os.path.exists(f'{d}/input.png'):
                m = load_zup(g, o['chosen'])
                os.makedirs(d, exist_ok=True)
                bare(m).export(f'{d}/gt.obj')
                imageio.imwrite(f'{d}/input.png', render_front(m))
            kept.append(n)
        except Exception as e:
            print(f'EXPORT-FAIL {n} {repr(e)[:60]}', flush=True)
    print(f'CURATED kept={len(kept)}', flush=True)

    # 몽타주: 채택 전 객체 gt 정면 렌더 그리드
    try:
        from PIL import Image, ImageDraw
        cell, cols = 180, 8
        rows = (len(kept) + cols - 1) // cols
        canvas = Image.new('RGB', (cols * cell, rows * (cell + 18)), 'white')
        dr = ImageDraw.Draw(canvas)
        for i, n in enumerate(sorted(kept)):
            im = Image.open(f'{OUT}/{n}/input.png').convert('RGB')
            im.thumbnail((cell, cell))
            x, y = (i % cols) * cell, (i // cols) * (cell + 18)
            canvas.paste(im, (x, y))
            dr.text((x + 4, y + cell + 2), n, fill='black')
        canvas.save(f'{ROOT}/temp/toys4k_orient_check.png')
        print('MONTAGE saved', flush=True)
    except Exception as e:
        print(f'MONTAGE-FAIL {repr(e)[:80]}', flush=True)

    # ---- (3) A/B 합성 ----
    todo = []
    for n in sorted(kept):
        d = f'{OUT}/{n}'
        if not os.path.exists(f'{d}/inputs/B_base_occluded.png'):
            r = subprocess.run([PY, f'{ROOT}/scripts/make_occluded_inputs.py',
                                '--image', f'{d}/input.png', '--out', f'{d}/inputs', '--base_frac', '0.25'],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f'OCC-FAIL {n}', flush=True); continue
        todo.append(n)
    print(f'inputs ready: {len(todo)}', flush=True)

    # ---- (4) TripoSR 일괄 recon ----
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
    print(f'DONE_TOYS4K_PIPELINE meshes={done}', flush=True)


if __name__ == '__main__':
    main()
