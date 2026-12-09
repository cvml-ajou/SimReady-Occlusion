#!/usr/bin/env python3
"""01 E1 전용. GSO 벤치마크 드라이버:
(1) 각 물체 input.png -> matched A/B 가림 합성 (make_occluded_inputs.py 재사용)
(2) 전체 이미지(물체×3: orig/A/B)를 TripoSR 한 번의 배치로 재구성 (GPU0)
출력: runs/gso_bench/{name}/inputs/*, runs/gso_bench/{name}/recon/{0,1,2}/mesh.obj
      (0=orig, 1=A_top, 2=B_base), runs/gso_bench/manifest.json"""
import os, sys, json, subprocess, shutil

ROOT = '/ssd/shpark/01_sim-occ'
PY = '/home/psh/.conda/envs/sim-occ/bin/python'
BENCH = f'{ROOT}/runs/gso_bench'

names = sorted(d for d in os.listdir(BENCH) if os.path.exists(f'{BENCH}/{d}/input.png'))
print(f'{len(names)} objects', flush=True)

# (1) 가림 합성
todo = []
for n in names:
    d = f'{BENCH}/{n}'
    if not os.path.exists(f'{d}/inputs/B_base_occluded.png'):
        r = subprocess.run([PY, f'{ROOT}/scripts/make_occluded_inputs.py',
                            '--image', f'{d}/input.png', '--out', f'{d}/inputs', '--base_frac', '0.25'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f'OCC-FAIL {n}: {r.stderr[-100:]}', flush=True)
            continue
    todo.append(n)
print(f'inputs ready: {len(todo)}', flush=True)

# (2) TripoSR 일괄 재구성 (한 번에 모델 로드)
imgs, mapping = [], {}
for n in todo:
    d = f'{BENCH}/{n}/inputs'
    for j, f in enumerate(['orig_cutout.png', 'A_top_occluded.png', 'B_base_occluded.png']):
        mapping[str(len(imgs))] = {'name': n, 'cond': ['orig', 'A_top', 'B_base'][j]}
        imgs.append(f'{d}/{f}')
json.dump(mapping, open(f'{BENCH}/manifest.json', 'w'), indent=1)

outdir = f'{BENCH}/_recon_flat'
need = [i for i in range(len(imgs)) if not os.path.exists(f'{outdir}/{i}/mesh.obj')]
if need:
    r = subprocess.run([PY, f'{ROOT}/TripoSR/run.py', *imgs,
                        '--output-dir', outdir, '--model-save-format', 'obj'],
                       capture_output=True, text=True)
    print('triposr rc=', r.returncode, flush=True)
    if r.returncode != 0:
        print(r.stderr[-500:], flush=True)
        sys.exit(1)

# (3) flat -> per-object 배치
done = 0
for idx, info in mapping.items():
    src = f'{outdir}/{idx}/mesh.obj'
    if not os.path.exists(src):
        continue
    dd = f"{BENCH}/{info['name']}/recon/{['orig', 'A_top', 'B_base'].index(info['cond'])}"
    os.makedirs(dd, exist_ok=True)
    if not os.path.exists(f'{dd}/mesh.obj'):
        shutil.copy(src, f'{dd}/mesh.obj')
    done += 1
print(f'DONE_GSO_RECON meshes={done}', flush=True)
