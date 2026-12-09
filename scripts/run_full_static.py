#!/usr/bin/env python3
"""01_sim-occ 전용. example 전수 × {orig, A(top-occ), B(base-occ)} 재구성 후
정적 안정성 descriptor 측정 + behavioral mismatch(가림 - 원본) 집계.
GPU는 재구성에만(짧음), descriptor는 CPU. 결과: runs/full_static/summary.json + table."""
import os, sys, subprocess, json, glob
ROOT = "/ssd/shpark/01_sim-occ"
PY = "/home/psh/.conda/envs/sim-occ/bin/python"
OUT = f"{ROOT}/runs/full_static"
os.makedirs(OUT, exist_ok=True)

imgs = sorted(glob.glob(f"{ROOT}/TripoSR/examples/*.png"))
sys.path.insert(0, f"{ROOT}/scripts")
from static_stability import descriptor

rows = {}
for img in imgs:
    name = os.path.splitext(os.path.basename(img))[0]
    od = f"{OUT}/{name}"
    os.makedirs(od, exist_ok=True)
    # 1) orig/A/B 입력 생성
    subprocess.run([PY, f"{ROOT}/scripts/make_occluded_inputs.py", "--image", img,
                    "--out", f"{od}/inputs", "--base_frac", "0.25"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # 2) 3개 재구성 (orig_cutout=0, A=1, B=2)
    subprocess.run([PY, f"{ROOT}/TripoSR/run.py",
                    f"{od}/inputs/orig_cutout.png", f"{od}/inputs/A_top_occluded.png",
                    f"{od}/inputs/B_base_occluded.png",
                    "--output-dir", f"{od}/recon", "--model-save-format", "obj"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # 3) descriptor
    d = {}
    for cond, idx in [("orig", 0), ("A_top", 1), ("B_base", 2)]:
        mp = f"{od}/recon/{idx}/mesh.obj"
        try:
            d[cond] = descriptor(mp)
        except Exception as e:
            d[cond] = {"error": str(e)}
    # 4) mismatch = |margin(cond) - margin(orig)|, over_stable = margin(cond)-margin(orig)>0
    def g(c, k):
        return d[c].get(k) if isinstance(d[c], dict) else None
    m_orig = g("orig", "margin_norm")
    summary = {"orig": d["orig"], "A_top": d["A_top"], "B_base": d["B_base"]}
    if m_orig is not None:
        for c in ["A_top", "B_base"]:
            mc = g(c, "margin_norm")
            if mc is not None:
                summary[f"{c}_margin_mismatch"] = round(abs(mc - m_orig), 4)
                summary[f"{c}_over_stable"] = bool(mc - m_orig > 0.02)
    rows[name] = summary
    print(f"{name:14s} orig_marg={g('orig','margin_norm')} A_marg={g('A_top','margin_norm')} "
          f"B_marg={g('B_base','margin_norm')}")

json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=2, ensure_ascii=False)
# 집계: B가 A보다 원본에서 더 벗어나는 비율 / B over-stable 비율
nB_worse = sum(1 for r in rows.values()
               if r.get("B_base_margin_mismatch", -1) > r.get("A_top_margin_mismatch", -1))
nB_over = sum(1 for r in rows.values() if r.get("B_base_over_stable"))
n = len(rows)
agg = {"n_objects": n, "B_mismatch>A_count": nB_worse, "B_over_stable_count": nB_over}
json.dump(agg, open(f"{OUT}/aggregate.json", "w"), indent=2)
print("\n=== AGG ===", json.dumps(agg))
print("DONE_01_FULL_STATIC")
