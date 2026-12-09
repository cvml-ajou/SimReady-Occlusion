#!/usr/bin/env python3
"""P2 v2 검증 시트 (temp/, 사용자 확인용): v1 prior와 v2(prior_v2b)의 pick이 달라진
물체들에 대해 B 입력 + 가시 실루엣 폭 프로파일 + 지면 외삽선(r_pred)을 그려
이미지-일관성 항이 왜 그 후보를 골랐는지 보인다. 시뮬 없음, CPU만."""
import json
import numpy as np
import imageio.v2 as iio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/ssd/shpark/01_sim-occ'
BASE_FRAC = 0.25

sel1 = json.load(open(f'{ROOT}/runs/p2_select.json'))
sel2 = json.load(open(f'{ROOT}/runs/p2_select_v2.json'))
feats = json.load(open(f'{ROOT}/runs/p2_img_features.json'))

for DS in ['gso', 'abo', 'legged', 'toys4k']:
    if DS not in sel2:
        continue
    bench = f'{ROOT}/runs/{"gso_bench" if DS == "gso" else DS + "_bench"}'
    cand = json.load(open(f'{ROOT}/runs/p2_candidates_{DS}.json'))
    GT = json.load(open(f'{ROOT}/runs/{DS}_eval.json'))['per_object']
    p1 = sel2[DS]['picks_per_object']['prior']
    p2 = sel2[DS]['picks_per_object']['prior_v2b']
    changed = [n for n in p1 if n in p2 and p1[n] != p2[n]
               and feats.get(DS, {}).get(n, {}).get('r_pred') is not None]
    # GT margin 대비 개선 폭이 큰 순으로 8개
    def gain(n):
        gm = GT[n]['gt'].get('margin')
        m1 = cand[n][p1[n]].get('margin')
        m2 = cand[n][p2[n]].get('margin')
        if gm is None or m1 is None or m2 is None:
            return 0
        return abs(m1 - gm) - abs(m2 - gm)
    changed.sort(key=gain, reverse=True)
    rows = changed[:8]
    if not rows:
        continue
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 3.1 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for ax_row, n in zip(axes, rows):
        f = feats[DS][n]
        im = iio.imread(f'{bench}/{n}/inputs/B_base_occluded.png')
        fg = (im[:, :, :3] < 250).any(axis=2)
        ys = np.where(fg.any(axis=1))[0]
        y0, y1 = ys.min(), ys.max()
        Hvis = y1 - y0 + 1
        ygnd = y0 + Hvis / (1 - BASE_FRAC) - 1
        ax = ax_row[0]
        ax.imshow(im)
        ax.axhline(y1, color='tab:orange', lw=1.5, label='occlusion cut')
        ax.axhline(min(ygnd, im.shape[0] - 1), color='tab:red', lw=1.5, ls='--', label='ground (extrap.)')
        ax.set_title(f'{n[:34]}\nB input', fontsize=8)
        ax.axis('off')
        ax.legend(fontsize=6, loc='lower right')
        # 폭 프로파일 + 외삽
        w = {}
        for y in range(y0, y1 + 1):
            cs = np.where(fg[y])[0]
            if len(cs):
                w[y] = cs.max() - cs.min() + 1
        nfit = max(8, int(0.18 * Hvis))
        fit_ys = [y for y in range(y1 - nfit + 1, y1 - 1) if y in w]
        ax = ax_row[1]
        ax.plot([w[y] for y in sorted(w)], sorted(w), color='gray', lw=1, label='visible width')
        if len(fit_ys) >= 5:
            A = np.polyfit(fit_ys, [w[y] for y in fit_ys], 1)
            ye = np.linspace(fit_ys[0], ygnd, 30)
            ax.plot(np.polyval(A, ye), ye, color='tab:red', ls='--', lw=1.5, label='extrapolation')
        ax.axhline(y1, color='tab:orange', lw=1)
        ax.axhline(ygnd, color='tab:red', lw=1, ls=':')
        ax.invert_yaxis()
        gm = GT[n]['gt'].get('margin')
        m1 = cand[n][p1[n]].get('margin')
        m2 = cand[n][p2[n]].get('margin')
        fmt = lambda v: 'NA' if v is None else f'{v:+.2f}'
        ax.set_title(f'r_pred={f["r_pred"]:.2f}   GT m={fmt(gm)}\n'
                     f'v1: {p1[n]} (m={fmt(m1)}) -> v2: {p2[n]} (m={fmt(m2)})', fontsize=8)
        ax.legend(fontsize=6)
        ax.tick_params(labelsize=6)
    fig.suptitle(f'{DS.upper()} — P2 v2 image-consistency: pick changes (v1 prior -> v2)', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    out = f'{ROOT}/temp/p2v2_pickchange_{DS}.png'
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'{out}  ({len(rows)} objects, changed total {len(changed)})')
print('DONE_P2V2_SHEET')
