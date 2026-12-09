#!/usr/bin/env python3
"""01 전용. Objaverse LVIS에서 '다리 달린' 카테고리 GT 다운로드 (GSO의 legged 보완).
출력: runs/legged/{uid}.glb + runs/legged_meta.json"""
import os, json, random
import objaverse
ROOT='/ssd/shpark/01_sim-occ'
OUT=f'{ROOT}/runs/legged'; os.makedirs(OUT,exist_ok=True)
CATS=['chair','armchair','rocking_chair','highchair','folding_chair','stool','table','coffee_table','horse','dog','cat','elephant','giraffe','deer','sheep','cow','zebra','pony']
PER=4
lvis=objaverse.load_lvis_annotations()
random.seed(7)
uids=[]; meta={}
for c in CATS:
    if c not in lvis: continue
    pick=random.sample(lvis[c],min(PER,len(lvis[c])))
    for u in pick: meta[u]=c
    uids+=pick
print('want',len(uids),flush=True)
objs=objaverse.load_objects(uids=uids,download_processes=4)
n=0
for u,pth in objs.items():
    dst=f'{OUT}/{u}.glb'
    if not os.path.exists(dst):
        os.link(pth,dst) if os.stat(pth).st_dev==os.stat(OUT).st_dev else __import__('shutil').copy(pth,dst)
    n+=1
json.dump(meta,open(f'{ROOT}/runs/legged_meta.json','w'),indent=1)
print(f'DONE_LEGGED n={n}',flush=True)
