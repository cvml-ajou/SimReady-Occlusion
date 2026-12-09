#!/usr/bin/env python3
"""
push_compare.py — 두 재구성 메시(A=윗부분가림, B=받침가림)를 같은 프로토콜로
바닥에 settle -> 점점 세게 옆으로 밀어 '몇에서 넘어지나(push-topple threshold)' 비교.

받침이 가려진 B가 더 약한 힘에서 넘어지면 = "받침 가림이 물리를 무너뜨린다"를 눈으로 확인.
GT 불필요. headless TinyRenderer로 push 장면 GIF 저장.

usage:
  python push_compare.py --mesh_a A/mesh.obj --mesh_b B/mesh.obj --out cmp_horse
"""
import argparse, os, math
import numpy as np
import trimesh
import pybullet as p
import pybullet_data
import imageio.v2 as imageio

PUSH_LEVELS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]  # 측면 impulse 크기 단계


def load_norm(path, target=0.2):
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    m.apply_translation(-m.bounds.mean(axis=0))
    m.apply_scale(target / max(m.extents))
    return m


def render(target, dist=0.7, yaw=45, pitch=-15, w=512, h=512):
    view = p.computeViewMatrixFromYawPitchRoll(target, dist, yaw, pitch, 0, 2)
    proj = p.computeProjectionMatrixFOV(45, w / h, 0.01, 10)
    img = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER)[2]
    return np.reshape(img, (h, w, 4))[:, :, :3].astype(np.uint8)


def settle_and_push(obj_path, push_impulse, out_gif=None):
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF('plane.urdf')
    m = load_norm(obj_path)
    tmp = obj_path + '.norm.obj'
    m.export(tmp)
    col = p.createCollisionShape(p.GEOM_MESH, fileName=tmp)
    vis = p.createVisualShape(p.GEOM_MESH, fileName=tmp, rgbaColor=[0.5, 0.7, 0.9, 1])
    minz = float(m.bounds[0][2])
    body = p.createMultiBody(0.2, col, vis, [0, 0, -minz + 0.02])
    p.changeDynamics(body, -1, lateralFriction=0.8)
    h = float(m.extents[2])
    # settle
    for _ in range(240):
        p.stepSimulation()
    frames = []
    if out_gif:
        frames.append(render([0, 0, h * 0.5]))
    # push: 측면 impulse를 무게중심 위쪽에 가함
    pos, _ = p.getBasePositionAndOrientation(body)
    p.applyExternalForce(body, -1, [push_impulse / 0.01, 0, 0],
                         [pos[0], pos[1], pos[2] + h * 0.4], p.WORLD_FRAME)
    q0 = p.getBasePositionAndOrientation(body)[1]
    for i in range(240):
        p.stepSimulation()
        if out_gif and i % 5 == 0:
            frames.append(render([0, 0, h * 0.5]))
    q1 = p.getBasePositionAndOrientation(body)[1]
    d = p.getDifferenceQuaternion(q0, q1)
    angle = 2 * math.acos(min(1.0, abs(d[3]))) * 180 / math.pi
    toppled = angle > 35.0
    if out_gif:
        frames.append(render([0, 0, h * 0.5]))
        imageio.mimsave(out_gif, frames, duration=0.05)
    p.disconnect()
    return toppled, angle


def threshold(obj_path, out_prefix):
    thr = None
    for lvl in PUSH_LEVELS:
        gif = f'{out_prefix}_push{lvl}.gif' if lvl in (0.2, 0.8) else None
        toppled, angle = settle_and_push(obj_path, lvl, gif)
        print(f'    push={lvl}: rot={angle:.0f}deg {"TOPPLE" if toppled else "ok"}')
        if toppled:
            thr = lvl
            break
    return thr if thr is not None else float('inf')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh_a', required=True, help='윗부분 가림 재구성')
    ap.add_argument('--mesh_b', required=True, help='받침 가림 재구성')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print('[A: 윗부분 가림]')
    ta = threshold(args.mesh_a, os.path.join(args.out, 'A'))
    print('[B: 받침 가림]')
    tb = threshold(args.mesh_b, os.path.join(args.out, 'B'))
    print('\n=== RESULT ===')
    print(f'A(top-occluded) push-topple threshold = {ta}')
    print(f'B(base-occluded) push-topple threshold = {tb}')
    if tb < ta:
        print('-> 받침 가린 B가 더 약한 힘에서 넘어짐 = 받침 가림이 물리 안정성을 무너뜨림 (가설 지지)')
    elif tb == ta:
        print('-> 동률. 이 물체/뷰에서는 효과가 약함 (다른 물체로 재시도 권장)')
    else:
        print('-> 예상과 반대. 케이스 확인 필요')


if __name__ == '__main__':
    main()
