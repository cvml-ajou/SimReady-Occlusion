#!/usr/bin/env python3
"""01_sim-occ 전용. 여러 example에 대해 받침가림(B) vs 윗부분가림(A) 쌍을 만들고
   재구성 -> push-topple 임계 비교를 일괄 실행. (이 폴더 안에서만 동작, 공유 없음)"""
import os, sys, subprocess, json
ROOT = "/ssd/shpark/01_sim-occ"
PY = "/home/psh/.conda/envs/sim-occ/bin/python"
objs = sys.argv[1:] or ["flamingo","unicorn","horse","tiger_girl","police_woman","robot"]
results = {}
for o in objs:
    img = f"{ROOT}/TripoSR/examples/{o}.png"
    if not os.path.exists(img):
        print(f"skip {o} (no image)"); continue
    od = f"{ROOT}/runs/batch/{o}"
    os.makedirs(od, exist_ok=True)
    subprocess.run([PY, f"{ROOT}/scripts/make_occluded_inputs.py","--image",img,"--out",f"{od}/inputs","--base_frac","0.25"], check=True)
    subprocess.run([PY, f"{ROOT}/TripoSR/run.py",
                    f"{od}/inputs/A_top_occluded.png", f"{od}/inputs/B_base_occluded.png",
                    "--output-dir", f"{od}/recon","--model-save-format","obj"], check=True)
    cp = subprocess.run([PY, f"{ROOT}/scripts/push_compare.py",
                    "--mesh_a", f"{od}/recon/0/mesh.obj","--mesh_b", f"{od}/recon/1/mesh.obj",
                    "--out", f"{od}/cmp"], capture_output=True, text=True)
    out = cp.stdout
    ta = tb = None
    for line in out.splitlines():
        if line.startswith("A(top"): ta = line.split("=")[-1].strip()
        if line.startswith("B(base"): tb = line.split("=")[-1].strip()
    results[o] = {"A_top_occ": ta, "B_base_occ": tb}
    print(f"### {o}: A(top)={ta}  B(base)={tb}")
json.dump(results, open(f"{ROOT}/runs/batch/summary.json","w"), indent=2)
print("\n==== SUMMARY ===="); print(json.dumps(results, indent=2))
