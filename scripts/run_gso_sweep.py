#!/usr/bin/env python3
"""01 E2 전용. 가림 강도 sweep: base_frac {0.10, 0.40} 로 A/B 입력 재합성 + TripoSR 일괄 재구성.
(0.25는 E1에서 완료.) 출력: runs/gso_bench/{name}/inputs_f{frac}/, recon_f{frac}/{1,2}/mesh.obj"""
import os, sys, json, subprocess, shutil

ROOT = '/ssd/shpark/01_sim-occ'
PY = '/home/psh/.conda/envs/sim-occ/bin/python'
BENCH = f'{ROOT}/runs/gso_bench'
FRACS = ['0.10', '0.40']

names = sorted(d for d in os.listdir(BENCH) if os.path.exists(f'{BENCH}/{d}/input.png'))
for frac in FRACS:
    tag = frac.replace('.', '')
    todo = []
    for n in names:
        d = f'{BENCH}/{n}'
        if not os.path.exists(f'{d}/inputs_f{tag}/B_base_occluded.png'):
            r = subprocess.run([PY, f'{ROOT}/scripts/make_occluded_inputs.py',
                                '--image', f'{d}/input.png', '--out', f'{d}/inputs_f{tag}', '--base_frac', frac],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f'OCC-FAIL {n} f={frac}', flush=True); continue
        todo.append(n)
    imgs, mapping = [], {}
    for n in todo:
        for j, f in enumerate(['A_top_occluded.png', 'B_base_occluded.png']):
            mapping[str(len(imgs))] = {'name': n, 'cond': ['A_top', 'B_base'][j]}
            imgs.append(f'{BENCH}/{n}/inputs_f{tag}/{f}')
    outdir = f'{BENCH}/_recon_flat_f{tag}'
    if any(not os.path.exists(f'{outdir}/{i}/mesh.obj') for i in range(len(imgs))):
        r = subprocess.run([PY, f'{ROOT}/TripoSR/run.py', *imgs,
                            '--output-dir', outdir, '--model-save-format', 'obj'],
                           capture_output=True, text=True)
        print(f'triposr f={frac} rc=', r.returncode, flush=True)
        if r.returncode != 0:
            print(r.stderr[-300:], flush=True); continue
    done = 0
    for idx, info in mapping.items():
        src = f'{outdir}/{idx}/mesh.obj'
        if not os.path.exists(src):
            continue
        dd = f"{BENCH}/{info['name']}/recon_f{tag}/{['A_top', 'B_base'].index(info['cond']) + 1}"
        os.makedirs(dd, exist_ok=True)
        if not os.path.exists(f'{dd}/mesh.obj'):
            shutil.copy(src, f'{dd}/mesh.obj')
        done += 1
    print(f'DONE frac={frac} meshes={done}', flush=True)
print('DONE_GSO_SWEEP', flush=True)
