#!/usr/bin/env python3
"""01 전용. Amodal3R baseline: GSO A/B 가림 입력 -> amodal 3D 복원 (env: amodal3r, GPU0).
mask 규약: <127=가려진 영역(복원 대상), 128..230=보이는 물체, >230=배경.
가려진 영역 = orig_cutout의 fg ∧ occluded 이미지에서 흰색인 픽셀.
출력: runs/gso_bench/{name}/recon_amodal3r/{1=A,2=B}/mesh.obj"""
import os
os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'
import sys, numpy as np, trimesh
from PIL import Image

sys.path.insert(0, '/ssd/shpark/01_sim-occ/Amodal3R')
from amodal3r.pipelines import Amodal3RImageTo3DPipeline

ROOT = '/ssd/shpark/01_sim-occ'
BENCH = f'{ROOT}/runs/gso_bench'
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 999


def build_mask(orig_p, occ_p):
    orig = np.array(Image.open(orig_p).convert('RGB')).astype(int)
    occ = np.array(Image.open(occ_p).convert('RGB')).astype(int)
    fg = (orig.sum(2) < 3 * 245)                      # orig_cutout: 흰 배경
    white_occ = (occ.sum(2) >= 3 * 245)
    hidden = fg & white_occ
    mask = np.full(fg.shape, 255, np.uint8)
    mask[fg] = 180
    mask[hidden] = 0
    return Image.fromarray(mask)


pipe = Amodal3RImageTo3DPipeline.from_pretrained('Sm0kyWu/Amodal3R')
pipe.cuda()

names = sorted(d for d in os.listdir(BENCH) if os.path.exists(f'{BENCH}/{d}/inputs/B_base_occluded.png'))[:LIMIT]
print(f'{len(names)} objects', flush=True)
done = 0
for i, n in enumerate(names):
    d = f'{BENCH}/{n}'
    for j, cond in [(1, 'A_top_occluded'), (2, 'B_base_occluded')]:
        outd = f'{d}/recon_amodal3r/{j}'; outp = f'{outd}/mesh.obj'
        if os.path.exists(outp):
            continue
        try:
            img = Image.open(f'{d}/inputs/{cond}.png').convert('RGB')
            mask = build_mask(f'{d}/inputs/orig_cutout.png', f'{d}/inputs/{cond}.png')
            out = pipe.run_multi_image([img], [mask], seed=1,
                                       sparse_structure_sampler_params={'steps': 12, 'cfg_strength': 7.5},
                                       slat_sampler_params={'steps': 12, 'cfg_strength': 3})
            mesh = out['mesh'][0]
            v = mesh.vertices.cpu().numpy() if hasattr(mesh.vertices, 'cpu') else mesh.vertices
            f = mesh.faces.cpu().numpy() if hasattr(mesh.faces, 'cpu') else mesh.faces
            os.makedirs(outd, exist_ok=True)
            trimesh.Trimesh(v, f, process=False).export(outp)
            done += 1
        except Exception as e:
            print(f'FAIL {n} {cond}: {repr(e)[:100]}', flush=True)
    if i % 10 == 0:
        print(f'{i}/{len(names)} done={done}', flush=True)
print(f'DONE_AMODAL3R_BENCH meshes={done}', flush=True)
