#!/usr/bin/env python3
"""temp용: Objaverse legged GT 3x4 gif (GT|orig|A|B).
row1: 2D 입력 (orig | A_top | B_base) — 정지
row2: 3D 동적 — settle 후 동일 push(물체별 레벨)로 밀기
row3: 3D 정적 — 충격 없음, drop+settle만
출력: temp/{obj}_3x3.gif"""
import sys, os, math, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data
import imageio.v2 as imageio
from PIL import Image, ImageDraw

ROOT = '/ssd/shpark/01_sim-occ'
OUT = f'{ROOT}/temp'
os.makedirs(OUT, exist_ok=True)
FS = f'{ROOT}/runs/legged_bench'
CELL = 250
NFR = 46          # 프레임 수 (양 행 동일)
# batch에서 측정된 B의 push-topple 임계값 (그 레벨로 세 패널 동일 push)
PUSH = {'robot': 0.05, 'police_woman': 0.1, 'horse': 0.4, 'unicorn': 0.1,
        'flamingo': 0.8, 'tiger_girl': 0.2}
DEFAULT_PUSH = 0.4


def load_norm(pth, mf=100000):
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
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def sim_frames(mesh_path, push, color):
    """단일 mesh 셀 시뮬: settle(전반) -> (push>0이면) impulse -> 후반. NFR 프레임 반환."""
    m = load_norm(mesh_path)
    td = tempfile.mkdtemp(prefix='t3_'); norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm)
    frames = []
    cid = None
    try:
        cid = p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.vhacd(norm, vh, f'{td}/l.txt', resolution=60000, maxNumVerticesPerCH=48)
        if not os.path.exists(vh):
            return None
        p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 480); p.loadURDF('plane.urdf')
        col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=norm, rgbaColor=color)
        b = p.createMultiBody(0.2, col, vis, [0, 0, -m.bounds[0][2] + 0.004])
        top = float(m.extents[2])
        pl = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.0014, 0.0014, top / 2 + 0.02],
                                 rgbaColor=[0.9, 0.12, 0.12, 1])
        p.createMultiBody(0, -1, pl, [0, 0, top / 2 + 0.02])   # 빨간 수직 기준선
        axv = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.0012, 0.0012, top / 2],
                                  rgbaColor=[1.0, 0.55, 0.1, 1])   # 주황 = 물체 고정축
        axb = p.createMultiBody(0, -1, axv, [0, 0, top / 2])
        p.changeDynamics(b, -1, lateralFriction=1.0, linearDamping=0.12, angularDamping=0.45,
                         contactStiffness=8000, contactDamping=400)

        def img():
            pos, orn = p.getBasePositionAndOrientation(b)
            R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
            c = np.array(pos) + R @ np.array([0, 0, top / 2])
            p.resetBasePositionAndOrientation(axb, c.tolist(), orn)
            v = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.075], 0.5, 38, -14, 0, 2)
            pr = p.computeProjectionMatrixFOV(45, 1.0, 0.01, 10)
            return np.reshape(p.getCameraImage(CELL, CELL, v, pr, renderer=p.ER_TINY_RENDERER)[2],
                              (CELL, CELL, 4))[:, :, :3].astype(np.uint8)
        settle_steps, post_steps = 2400, 720
        cap1, cap2 = 14, 32   # settle에서 16프레임, push 후 30프레임
        for i in range(settle_steps):
            p.stepSimulation()
            if i % (settle_steps // cap1) == 0 and len(frames) < cap1:
                frames.append(img())
        if push > 0:
            h = float(m.extents[2]); pos, _ = p.getBasePositionAndOrientation(b)
            p.applyExternalForce(b, -1, [push / 0.01, 0, 0],
                                 [pos[0], pos[1], pos[2] + h * 0.4], p.WORLD_FRAME)
        for i in range(post_steps):
            p.stepSimulation()
            if i % (post_steps // cap2) == 0 and len(frames) < NFR:
                frames.append(img())
        while len(frames) < NFR:
            frames.append(img())
        return frames
    except Exception:
        return None
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass
        shutil.rmtree(td, ignore_errors=True); gc.collect()


def cell_2d(pth):
    im = Image.open(pth).convert('RGB')
    im.thumbnail((CELL, CELL))
    canvas = Image.new('RGB', (CELL, CELL), 'white')
    canvas.paste(im, ((CELL - im.width) // 2, (CELL - im.height) // 2))
    return canvas


COLORS = [[0.55, 0.55, 0.6, 1], [0.4, 0.7, 0.45, 1], [0.45, 0.6, 0.9, 1], [0.9, 0.5, 0.4, 1]]   # GT/orig/A/B
LM, TM = 88, 46   # 좌측 라벨, 상단 라벨 여백

objs = sorted(d for d in os.listdir(FS) if os.path.isdir(f'{FS}/{d}') and os.path.exists(f'{FS}/{d}/recon/2/mesh.obj'))
for obj in objs:
    outp = f'{OUT}/legged_{obj}_3x4.gif'
    if os.path.exists(outp):
        continue
    ip = f'{FS}/{obj}/inputs'
    r2d = [cell_2d(f'{FS}/{obj}/input.png'), cell_2d(f'{ip}/orig_cutout.png'), cell_2d(f'{ip}/A_top_occluded.png'), cell_2d(f'{ip}/B_base_occluded.png')]
    push = PUSH.get(obj, DEFAULT_PUSH)
    dyn, sta = [], []
    ok = True
    paths = [f'{FS}/{obj}/gt.obj'] + [f'{FS}/{obj}/recon/{j}/mesh.obj' for j in range(3)]
    for j, mp in enumerate(paths):
        fd = sim_frames(mp, push, COLORS[j])
        fs_ = sim_frames(mp, 0.0, COLORS[j])
        if fd is None or fs_ is None:
            ok = False; break
        dyn.append(fd); sta.append(fs_)
    if not ok:
        print('skip', obj, flush=True); continue

    W, H = LM + CELL * 4, TM + CELL * 3
    col_titles = ['GT', 'orig', 'A (top-occ)', 'B (base-occ)']
    row_titles = ['2D input', f'3D dynamic\npush={push}', '3D static\n(no push)']
    frames_out = []
    for t in range(NFR):
        canvas = Image.new('RGB', (W, H), 'white')
        d = ImageDraw.Draw(canvas)
        for c in range(4):
            d.text((LM + c * CELL + CELL // 2 - 28, 14), col_titles[c], fill='black')
            canvas.paste(r2d[c], (LM + c * CELL, TM))
            canvas.paste(Image.fromarray(dyn[c][t]), (LM + c * CELL, TM + CELL))
            canvas.paste(Image.fromarray(sta[c][t]), (LM + c * CELL, TM + CELL * 2))
        for r in range(3):
            d.multiline_text((6, TM + r * CELL + CELL // 2 - 12), row_titles[r], fill='black')
        d.line([(LM, TM), (W, TM)], fill='gray');
        for r in range(1, 3):
            d.line([(LM, TM + r * CELL), (W, TM + r * CELL)], fill='gray')
        frames_out.append(np.array(canvas))
    imageio.mimsave(outp, frames_out, duration=0.07)
    print('saved', obj, f'push={push}', flush=True)
print('DONE_3X3', flush=True)
