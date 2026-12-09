#!/usr/bin/env python3
"""01 E1 전용. GSO(Google Scanned Objects) 다운로드 — 벤치마크 확장용 GT mesh 확보.
Fuel API에서 모델 목록을 받아 N개를 runs/gso/{name}/ 에 추출 (model.obj + texture).
02와 완전 독립 (01 전용 데이터).
usage: python download_gso.py [N=90]"""
import os, sys, io, json, time, zipfile, urllib.request

ROOT = '/ssd/shpark/01_sim-occ'
OUT = f'{ROOT}/runs/gso'
os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 90
API = 'https://fuel.gazebosim.org/1.0/GoogleResearch/models'


def get(url, retries=3):
    for t in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-benchmark/0.1'})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            print(f'  retry {t + 1} {repr(e)[:60]}', flush=True)
            time.sleep(3 * (t + 1))
    return None


names, page = [], 1
while len(names) < N * 3 and page <= 20:   # 여유있게 목록 확보 (실패 대비 3배)
    raw = get(f'{API}?page={page}&per_page=100')
    if raw is None:
        break
    batch = json.loads(raw)
    if not batch:
        break
    names += [m['name'] for m in batch]
    page += 1
print(f'listed {len(names)} models', flush=True)

done = sum(1 for n in os.listdir(OUT) if os.path.exists(f'{OUT}/{n}/model.obj'))
for name in names:
    if done >= N:
        break
    d = f'{OUT}/{name}'
    if os.path.exists(f'{d}/model.obj'):
        continue
    raw = get(f'{API}/{urllib.request.quote(name)}.zip')
    if raw is None:
        print(f'SKIP {name} (download fail)', flush=True)
        continue
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        os.makedirs(d, exist_ok=True)
        for zn in z.namelist():
            if zn.endswith('meshes/model.obj'):
                open(f'{d}/model.obj', 'wb').write(z.read(zn))
            elif zn.endswith('meshes/model.mtl'):
                open(f'{d}/model.mtl', 'wb').write(z.read(zn))
            elif zn.endswith('materials/textures/texture.png'):
                open(f'{d}/texture.png', 'wb').write(z.read(zn))
        if os.path.exists(f'{d}/model.obj'):
            done += 1
            if done % 10 == 0:
                print(f'{done}/{N}', flush=True)
    except Exception as e:
        print(f'SKIP {name} {repr(e)[:60]}', flush=True)
print(f'DONE_GSO_DOWNLOAD n={done}', flush=True)
