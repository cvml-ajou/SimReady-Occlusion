#!/usr/bin/env python3
"""01 P2 v1 선택 규칙 + 집계 (p2_sample.py 결과 위에서 후처리, 시뮬 없음).
규칙:
  fixed:<cand>   : 항상 그 후보 (진단용; raw = B baseline 재현)
  oracle         : per-object GT thr에 최근접 (tie-break: |margin-GT margin|) — 상한선
  prior          : reference-free. leave-one-out 데이터셋 GT 분포(median thr, median margin)에
                   (thr/NLEV, margin) 거리 최소 후보. 물체 자신의 GT는 안 씀.
지표: mean |thr-thr_GT|, over-stable %(margin>GT+0.05), under-stable n(thr<thr_GT)
출력: runs/p2_select.json + 콘솔 표"""
import json, numpy as np

ROOT = '/ssd/shpark/01_sim-occ'
NLEV = 6
CANDS = ['raw', 'taper', 'shrink60', 'shrink40', 'flare130', 'legs4', 'rim8', 'pedestal']


def metrics(rows):
    """rows: list of (gt_thr, gt_margin, thr, margin)"""
    ok = [(gt, gm, t, mg) for gt, gm, t, mg in rows if t is not None]
    if not ok:
        return None
    mm = float(np.mean([abs(t - gt) for gt, gm, t, mg in ok]))
    ov = [mg is not None and gm is not None and mg > gm + 0.05 for gt, gm, t, mg in ok]
    un = sum(1 for gt, gm, t, mg in ok if t < gt)
    return {'n': len(ok), 'thr_mismatch': round(mm, 2),
            'over_stable_pct': round(100 * sum(ov) / len(ov), 1),
            'under_stable_n': un}


def valid(c):
    return c and c.get('built') and c['thr_idx'] is not None


out = {}
for DS in ['gso', 'abo', 'legged', 'toys4k']:
    try:
        cand = json.load(open(f'{ROOT}/runs/p2_candidates_{DS}.json'))
    except FileNotFoundError:
        continue
    GT = json.load(open(f'{ROOT}/runs/{DS}_eval.json'))['per_object']
    names = [n for n in cand if n in GT and GT[n].get('gt') and GT[n]['gt']['thr_idx'] is not None]
    res = {}

    # fixed 후보별
    for cn in CANDS:
        rows = [(GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin'),
                 cand[n][cn]['thr_idx'], cand[n][cn]['margin'])
                for n in names if valid(cand[n].get(cn))]
        res[f'fixed:{cn}'] = metrics(rows)

    # oracle-select (상한선)
    rows, picks_o = [], {}
    for n in names:
        gt_t, gt_m = GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin')
        cs = [(cn, cand[n][cn]) for cn in CANDS if valid(cand[n].get(cn))]
        if not cs:
            continue
        best = min(cs, key=lambda x: (abs(x[1]['thr_idx'] - gt_t),
                                      abs((x[1]['margin'] or 9) - (gt_m or 0))))
        picks_o[n] = best[0]
        rows.append((gt_t, gt_m, best[1]['thr_idx'], best[1]['margin']))
    res['oracle'] = metrics(rows)

    # oracle-balanced: thr와 margin을 동시에 (정적/동적 균형 상한선)
    rows = []
    for n in names:
        gt_t, gt_m = GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin')
        cs = [(cn, cand[n][cn]) for cn in CANDS if valid(cand[n].get(cn))]
        if not cs:
            continue
        best = min(cs, key=lambda x: abs(x[1]['thr_idx'] - gt_t) / NLEV
                   + abs((x[1]['margin'] if x[1]['margin'] is not None else 9) - (gt_m or 0)))
        rows.append((gt_t, gt_m, best[1]['thr_idx'], best[1]['margin']))
    res['oracle_bal'] = metrics(rows)

    # reference-free prior (LOO 데이터셋 GT 분포)
    rows, picks_p = [], {}
    for n in names:
        others = [m for m in names if m != n]
        med_t = float(np.median([GT[m]['gt']['thr_idx'] for m in others]))
        med_m = float(np.median([GT[m]['gt']['margin'] for m in others
                                 if GT[m]['gt'].get('margin') is not None]))
        cs = [(cn, cand[n][cn]) for cn in CANDS if valid(cand[n].get(cn))]
        if not cs:
            continue
        best = min(cs, key=lambda x: abs(x[1]['thr_idx'] - med_t) / NLEV
                   + abs((x[1]['margin'] if x[1]['margin'] is not None else 9) - med_m))
        picks_p[n] = best[0]
        rows.append((GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin'),
                     best[1]['thr_idx'], best[1]['margin']))
    res['prior'] = metrics(rows)

    # pick 분포
    def dist(picks):
        d = {}
        for v in picks.values():
            d[v] = d.get(v, 0) + 1
        return dict(sorted(d.items(), key=lambda x: -x[1]))
    out[DS] = {'metrics': res, 'oracle_picks': dist(picks_o), 'prior_picks': dist(picks_p),
               'picks_per_object': {'oracle': picks_o, 'prior': picks_p}}

    print(f'\n=== {DS.upper()} (n={len(names)}) ===')
    print(f'{"rule":<16}{"thr_mm":>8}{"over%":>8}{"under_n":>9}')
    for k, v in res.items():
        if v:
            print(f'{k:<16}{v["thr_mismatch"]:>8}{v["over_stable_pct"]:>8}{v["under_stable_n"]:>9}')
    print('oracle picks:', dist(picks_o))
    print('prior  picks:', dist(picks_p))

json.dump(out, open(f'{ROOT}/runs/p2_select.json', 'w'), indent=1)
print('\nDONE_P2_SELECT')
