#!/usr/bin/env python3
"""01_sim-occ 전용. 한 물체의 orig/A(top-occ)/B(base-occ) 재구성을 나란히 놓고
동시에 drop하는 gif 생성 (TripoSR +z-up, vhacd). 공감용 시각물.
usage: python render_triplet.py --name horse"""
import argparse, os, math
import numpy as np, trimesh
import pybullet as p, pybullet_data, imageio.v2 as imageio

ROOT = "/ssd/shpark/01_sim-occ"


def load(path, target=0.18):
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(target / max(m.extents))
    return m


def add(path, x, color):
    m = load(path); norm = path + '.tn.obj'; m.export(norm); vh = norm + '.tvh.obj'
    p.vhacd(norm, vh, norm + '.log', resolution=50000)
    col = p.createCollisionShape(p.GEOM_MESH, fileName=vh)
    vis = p.createVisualShape(p.GEOM_MESH, fileName=norm, rgbaColor=color)
    minz = float(m.bounds[0][2])
    b = p.createMultiBody(0.2, col, vis, [x, 0, -minz + 0.01])
    p.changeDynamics(b, -1, lateralFriction=0.8)
    return b


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True)
    a = ap.parse_args()
    rec = f"{ROOT}/runs/full_static/{a.name}/recon"
    out = f"{ROOT}/runs/full_static/{a.name}"
    p.connect(p.DIRECT); p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81); p.loadURDF('plane.urdf')
    add(f"{rec}/0/mesh.obj", -0.45, [0.4, 0.7, 0.4, 1])   # orig green
    add(f"{rec}/1/mesh.obj", 0.0, [0.4, 0.6, 0.9, 1])     # A blue
    add(f"{rec}/2/mesh.obj", 0.45, [0.9, 0.5, 0.4, 1])    # B red

    def img():
        v = p.computeViewMatrixFromYawPitchRoll([0, 0, 0.08], 1.4, 35, -18, 0, 2)
        pr = p.computeProjectionMatrixFOV(45, 2.2, 0.01, 10)
        return np.reshape(p.getCameraImage(900, 410, v, pr, renderer=p.ER_TINY_RENDERER)[2], (410, 900, 4))[:, :, :3].astype(np.uint8)
    frames = [img()] * 6
    for i in range(420):
        p.stepSimulation()
        if i % 7 == 0:
            frames.append(img())
    frames += [img()] * 8
    imageio.mimsave(f"{out}/triplet_drop.gif", frames, duration=0.05)
    imageio.imwrite(f"{out}/triplet_settled.png", frames[-1])
    p.disconnect()
    print(f"saved {out}/triplet_drop.gif (left=orig green, mid=top-occ blue, right=base-occ red)")


if __name__ == '__main__':
    main()
