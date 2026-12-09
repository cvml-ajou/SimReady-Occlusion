#!/usr/bin/env python3
"""01_sim-occ 전용. per-object 수동 orientation 라벨링 툴 (headless).
02와 코드/JSON 공유하지 않음 (독립 구현). 01은 TripoSR 단일 백본.

대상 mesh: runs/full_static/{obj}/recon/{0,1,2}/mesh.obj  (0=orig,1=A_top,2=B_base)
           runs/batch/{obj}/recon/{0,1}/mesh.obj          (0=A,1=B)
id 스킴  : "full_static/horse/0" 처럼 상대경로(../mesh.obj 제외).

워크플로:
  1) sheets : 각 mesh 를 후보 up-자세로 렌더한 번호 montage PNG 생성 + orient_labels.json(기본 1).
  2) (사람) runs/orient_review/*.png 보고 orient_labels.json 에서 각 id 를 똑바로 선 번호로 수정.
              값 = 1..6 또는 [axis,pitch,roll] 또는 [ax,ay,az,deg].
  3) fine   : 특정 id 의 미세 tilt 그리드(측면+수직선) 렌더 -> [axis,p,r] 정밀화.
  4) verify : 라벨대로 실제 drop gif 로 시작 자세 최종 확인.
모든 re-experiment 는 이 JSON 을 읽어 rot(id) 를 물리 전에 적용.

후보 legend (candidate -> 어느 로컬 축을 world +Z(위)로):
  1:+Z raw  2:-Z  3:+Y up  4:-Y up  5:+X up  6:-X up
"""
import os, sys, json, math, glob, argparse, gc, tempfile, shutil
import numpy as np, trimesh
import pybullet as p, pybullet_data

ROOT = '/ssd/shpark/01_sim-occ'

CAND = {
    1: np.eye(4),
    2: trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]),
    3: trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]),
    4: trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]),
    5: trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 1, 0]),
    6: trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]),
}
LEGEND = {1: '+Z raw', 2: '-Z', 3: '+Y up', 4: '-Y up', 5: '+X up', 6: '-X up'}
LABELS_PATH = f'{ROOT}/runs/orient_labels.json'


def rot_from_label(v):
    if isinstance(v, (list, tuple)):
        if len(v) == 4:
            ax = np.array(v[:3], float); ax = ax / (np.linalg.norm(ax) + 1e-9)
            return trimesh.transformations.rotation_matrix(math.radians(v[3]), ax)
        if len(v) == 3:
            R0 = CAND[int(v[0])].copy()
            Rp = trimesh.transformations.rotation_matrix(math.radians(v[1]), [1, 0, 0])
            Rr = trimesh.transformations.rotation_matrix(math.radians(v[2]), [0, 1, 0])
            return Rr @ Rp @ R0
    return CAND[int(v)].copy()


def id_to_path(i):
    return f'{ROOT}/runs/{i}/mesh.obj'


def all_ids():
    ids = []
    for pat in ['full_static/*/recon/*/mesh.obj', 'batch/*/recon/*/mesh.obj']:
        for f in sorted(glob.glob(f'{ROOT}/runs/{pat}')):
            ids.append(os.path.relpath(os.path.dirname(f), f'{ROOT}/runs'))
    return ids


def load_raw(path, mf=60000):
    if not os.path.exists(path) or os.path.getsize(path) > 80 * 1024 * 1024:
        return None
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if len(m.faces) > mf:
        try:
            import fast_simplification as fs
            vv, ff = fs.simplify(np.asarray(m.vertices), np.asarray(m.faces), target_reduction=1 - mf / len(m.faces))
            m = trimesh.Trimesh(vv, ff, process=False)
        except Exception:
            pass
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    return m


def place(raw, R):
    m = raw.copy(); m.apply_transform(R)
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def snap(m, color=(0.55, 0.6, 0.75, 1), cam='iso', plumb=True):
    td = tempfile.mkdtemp(prefix='ol1_'); f = f'{td}/m.obj'; m.export(f)
    try:
        bodies = []
        vs = p.createVisualShape(p.GEOM_MESH, fileName=f, rgbaColor=color)
        bodies.append(p.createMultiBody(0, -1, vs, [0, 0, 0]))
        if plumb:
            top = float(m.bounds[1][2])
            pl = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.0015, 0.0015, top / 2 + 0.02],
                                     rgbaColor=[0.9, 0.15, 0.15, 1])
            bodies.append(p.createMultiBody(0, -1, pl, [0, 0, top / 2 + 0.02]))
            gr = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.14, 0.14, 0.0008], rgbaColor=[0.8, 0.8, 0.85, 1])
            bodies.append(p.createMultiBody(0, -1, gr, [0, 0, 0]))
        if cam == 'side':
            v = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.09], 0.5, 0, -6, 0, 2)
        else:
            v = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.09], 0.46, 42, -22, 0, 2)
        pr = p.computeProjectionMatrixFOV(45, 1.0, 0.01, 10)
        img = np.reshape(p.getCameraImage(300, 300, v, pr, renderer=p.ER_TINY_RENDERER)[2],
                         (300, 300, 4))[:, :, :3].astype(np.uint8)
        for b in bodies:
            p.removeBody(b)
        return img
    finally:
        shutil.rmtree(td, ignore_errors=True)


def cmd_sheets(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    outdir = f'{ROOT}/runs/orient_review'; os.makedirs(outdir, exist_ok=True)
    labels = json.load(open(LABELS_PATH)) if os.path.exists(LABELS_PATH) else {}
    ids = a.ids if a.ids else all_ids()
    p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    done = 0
    for i in ids:
        outp = f"{outdir}/{i.replace('/', '__')}.png"
        if os.path.exists(outp) and not a.force:
            labels.setdefault(i, 1); continue
        raw = load_raw(id_to_path(i))
        if raw is None:
            continue
        fig, ax = plt.subplots(2, 3, figsize=(7.5, 5.2))
        for k, c in enumerate([1, 2, 3, 4, 5, 6]):
            axx = ax[k // 3][k % 3]; axx.imshow(snap(place(raw, CAND[c]))); axx.set_xticks([]); axx.set_yticks([])
            axx.set_title(f'[{c}] {LEGEND[c]}', fontsize=11)
        fig.suptitle(f'{i}   (pick UPRIGHT number -> orient_labels.json)', fontsize=9)
        plt.tight_layout(); plt.savefig(outp, dpi=95, bbox_inches='tight'); plt.close(fig)
        labels.setdefault(i, 1); done += 1
    json.dump(labels, open(LABELS_PATH, 'w'), indent=1)
    p.disconnect()
    print(f'DONE sheets={done} -> {outdir}\nlabels: {LABELS_PATH}', flush=True)


def cmd_fine(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    outdir = f'{ROOT}/runs/orient_review'; os.makedirs(outdir, exist_ok=True)
    labels = json.load(open(LABELS_PATH))
    grid = [-20, -10, 0, 10, 20]
    p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    for i in a.ids:
        lab = labels.get(i, 1); axis = int(lab[0]) if isinstance(lab, (list, tuple)) else int(lab)
        raw = load_raw(id_to_path(i))
        fig, ax = plt.subplots(len(grid), len(grid), figsize=(10, 10))
        for ip, pt in enumerate(grid):
            for ir, rl in enumerate(grid):
                axx = ax[ip][ir]; axx.imshow(snap(place(raw, rot_from_label([axis, pt, rl])), cam='side'))
                axx.set_xticks([]); axx.set_yticks([])
                axx.set_title(f'p={pt},r={rl}', fontsize=7, color=('green' if pt == 0 and rl == 0 else 'black'))
        fig.suptitle(f'{i}  (axis={axis})  pick VERTICAL cell -> label [{axis},p,r]', fontsize=10)
        plt.tight_layout(); plt.savefig(f"{outdir}/fine_{i.replace('/', '__')}.png", dpi=95, bbox_inches='tight'); plt.close(fig)
        print('fine', i, flush=True)
    p.disconnect()
    print('DONE fine', flush=True)


def cmd_verify(a):
    import imageio.v2 as imageio
    labels = json.load(open(LABELS_PATH))
    outdir = f'{ROOT}/runs/orient_verify'; os.makedirs(outdir, exist_ok=True)
    ids = a.ids if a.ids else list(labels.keys())[:a.n]
    for i in ids:
        raw = load_raw(id_to_path(i))
        if raw is None:
            continue
        m = place(raw, rot_from_label(labels[i]))
        td = tempfile.mkdtemp(prefix='ov1_'); norm = f'{td}/m.obj'; vh = f'{td}/m.vh.obj'; m.export(norm)
        try:
            p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.vhacd(norm, vh, f'{td}/l.txt', resolution=60000, maxNumVerticesPerCH=48)
            p.setGravity(0, 0, -9.81); p.setTimeStep(1 / 480); p.loadURDF('plane.urdf')
            col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
            vis = p.createVisualShape(p.GEOM_MESH, fileName=norm, rgbaColor=[0.5, 0.6, 0.85, 1])
            b = p.createMultiBody(0.2, col, vis, [0, 0, -m.bounds[0][2] + 0.002])
            p.changeDynamics(b, -1, lateralFriction=1.0, linearDamping=0.05, angularDamping=0.15,
                             contactStiffness=8000, contactDamping=400)

            def img():
                v = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.09], 0.5, 42, -20, 0, 2)
                pr = p.computeProjectionMatrixFOV(45, 1.3, 0.01, 10)
                return np.reshape(p.getCameraImage(460, 360, v, pr, renderer=p.ER_TINY_RENDERER)[2],
                                  (360, 460, 4))[:, :, :3].astype(np.uint8)
            fr = [img()] * 6
            for k in range(720):
                p.stepSimulation()
                if k % 12 == 0:
                    fr.append(img())
            imageio.mimsave(f"{outdir}/{i.replace('/', '__')}.gif", fr, duration=0.05)
            print('verify', i, flush=True)
        finally:
            try:
                p.disconnect()
            except Exception:
                pass
            shutil.rmtree(td, ignore_errors=True); gc.collect()
    print(f'DONE verify -> {outdir}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sheets'); s.add_argument('--ids', nargs='*'); s.add_argument('--force', action='store_true'); s.set_defaults(func=cmd_sheets)
    fn = sub.add_parser('fine'); fn.add_argument('--ids', nargs='+', required=True); fn.set_defaults(func=cmd_fine)
    v = sub.add_parser('verify'); v.add_argument('--ids', nargs='*'); v.add_argument('--n', type=int, default=10); v.set_defaults(func=cmd_verify)
    a = ap.parse_args(); a.func(a)
