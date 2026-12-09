#!/usr/bin/env python3
"""01_sim-occ 전용 물리 eval (수정판).
변경점: (1) V-HACD convex DECOMPOSITION collision (단일 hull 금지 - 받침 신호 보존)
        (2) TripoSR +z-up 유지(회전 불필요), 똑바로 놓고 settle
        (3) settle 후 tilt를 sanity로 기록(시작 자세가 잘못 누웠는지 탐지)
push-topple threshold 측정. GT 불필요. headless.
"""
import argparse, os, math
import numpy as np
import trimesh
import pybullet as p
import pybullet_data
import imageio.v2 as imageio

PUSH_LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]


def load_norm(path, target=0.2):
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    m.apply_translation(-m.bounds.mean(axis=0))
    m.apply_scale(target / max(m.extents))
    return m


def vhacd_collision(norm_obj):
    out = norm_obj + '.vhacd.obj'
    if not os.path.exists(out):
        log = norm_obj + '.vhacd.log'
        p.vhacd(norm_obj, out, log, resolution=100000, maxNumVerticesPerCH=64)
    return out


def tilt_deg(q):
    # world +z가 물체에서 얼마나 기울었나
    R = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
    up = R[:, 2]
    return math.degrees(math.acos(max(-1, min(1, up[2]))))


def run_once(mesh_path, push, gif=None):
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF('plane.urdf')
    m = load_norm(mesh_path)
    norm = mesh_path + '.norm.obj'
    m.export(norm)
    colobj = vhacd_collision(norm)
    col = p.createCollisionShape(p.GEOM_MESH, fileName=colobj)
    vis = p.createVisualShape(p.GEOM_MESH, fileName=norm, rgbaColor=[0.55, 0.45, 0.35, 1])
    minz = float(m.bounds[0][2]); h = float(m.extents[2])
    body = p.createMultiBody(0.2, col, vis, [0, 0, -minz + 0.005])
    p.changeDynamics(body, -1, lateralFriction=0.8)
    frames = []
    for i in range(240):
        p.stepSimulation()
        if gif and i % 8 == 0:
            frames.append(_img(h))
    settle_tilt = tilt_deg(p.getBasePositionAndOrientation(body)[1])
    q0 = p.getBasePositionAndOrientation(body)[1]
    pos = p.getBasePositionAndOrientation(body)[0]
    p.applyExternalForce(body, -1, [push / 0.01, 0, 0], [pos[0], pos[1], pos[2] + h * 0.4], p.WORLD_FRAME)
    for i in range(240):
        p.stepSimulation()
        if gif and i % 6 == 0:
            frames.append(_img(h))
    q1 = p.getBasePositionAndOrientation(body)[1]
    d = p.getDifferenceQuaternion(q0, q1)
    push_rot = 2 * math.acos(min(1.0, abs(d[3]))) * 180 / math.pi
    if gif:
        imageio.mimsave(gif, frames, duration=0.06)
    p.disconnect()
    return settle_tilt, push_rot


def _img(h):
    view = p.computeViewMatrixFromYawPitchRoll([0, 0, h * 0.5], 0.7, 45, -12, 0, 2)
    proj = p.computeProjectionMatrixFOV(45, 1, 0.01, 10)
    img = p.getCameraImage(420, 420, view, proj, renderer=p.ER_TINY_RENDERER)[2]
    return np.reshape(img, (420, 420, 4))[:, :, :3].astype(np.uint8)


def threshold(mesh_path, gif_prefix=None):
    settle = None
    for lvl in PUSH_LEVELS:
        gif = f'{gif_prefix}_push{lvl}.gif' if (gif_prefix and lvl == 0.2) else None
        st, rot = run_once(mesh_path, lvl, gif)
        if settle is None:
            settle = st
        if rot > 35.0:
            return settle, lvl
    return settle, float('inf')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--gif_prefix', default=None)
    args = ap.parse_args()
    settle, thr = threshold(args.mesh, args.gif_prefix)
    print(f'settle_tilt={settle:.1f}deg  push_topple_threshold={thr}')
