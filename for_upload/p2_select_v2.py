#!/usr/bin/env python3
"""01 P2 v2: 이미지-일관성 항을 추가한 선택 규칙 (p2_candidates_* 위 후처리, 시뮬 없음, CPU).

v1 prior의 문제: LOO 데이터셋 GT median(margin)으로만 당기므로 물체별 증거 없이
데이터셋-전형적 안정성으로 수렴 → 정적 과안정 (GSO 52.2%, ABO 20.0%).

v2 아이디어 (사용자 방향: 가시 실루엣 taper 증거로 후보 채점):
  B 입력 이미지에서 가시 실루엣의 하단 폭 추세를 지면까지 선형 외삽 →
  예측 받침폭 비율 r_pred = w(ground)/w(cut).
  각 후보 mesh의 실제 받침폭 비율 r_cand = w(bottom)/w(cut)를 기하로 측정.
  이미지 항 = |r_cand - r_pred|.

규칙:
  prior      : v1 재현 (thr-median + margin-median)
  prior_v2   : thr-median + margin-median + LAM*img
  prior_v2b  : thr-median + LAM*img (margin-median 제거 — 이미지 증거가 margin prior 대체)
지표/유효성 판정은 p2_select.py와 동일. 출력: runs/p2_select_v2.json
usage: p2_select_v2.py [lam_sweep]   # lam_sweep 주면 LAM 0.25/0.5/1.0/2.0 표만 출력
"""
# UPLOAD_ONLY: execution intentionally disabled in this submission copy.
raise RuntimeError("UPLOAD_ONLY: execution intentionally disabled.")

import os, sys, json, math
import numpy as np, trimesh
from scipy.spatial import ConvexHull

ROOT = '__UPLOAD_ONLY_PROJECT_ROOT__'
NLEV = 6
BASE_FRAC = 0.25
CANDS = ['raw', 'taper', 'shrink60', 'shrink40', 'flare130', 'legs4', 'rim8', 'pedestal']
LAM = 0.25  # 이미지 항 가중 (GSO+ABO 합산 sweep에서 선택, 전 데이터셋 공통)
CACHE = f'{ROOT}/runs/p2_img_features.json'

# ---------- 기하 (p2_sample.py와 동일 규약: 정규화, zcut=BASE_FRAC*H) ----------

def load_norm(path, mf=120000):
    if not os.path.exists(path):
        return None
    m = trimesh.load(path, force='mesh')
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if len(m.faces) > mf:
        try:
            import fast_simplification as fs
            v, f = fs.simplify(np.asarray(m.vertices), np.asarray(m.faces), target_reduction=1 - mf / len(m.faces))
            m = trimesh.Trimesh(v, f, process=False)
        except Exception:
            pass
    m.apply_translation(-m.bounds.mean(axis=0)); m.apply_scale(0.18 / max(m.extents))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def hull_at(m, z, dz=0.008):
    V = np.asarray(m.vertices)
    sl = V[(V[:, 2] > z - dz) & (V[:, 2] < z + dz)][:, :2]
    if len(sl) < 3:
        return None, None
    try:
        h = ConvexHull(sl)
        return sl[h.vertices], sl.mean(0)
    except Exception:
        return None, None


def band_scale(m, zcut, fb):
    mm = m.copy(); V = np.asarray(mm.vertices).copy()
    poly, c = hull_at(mm, zcut)
    if c is None:
        c = V[V[:, 2] < zcut][:, :2].mean(0) if (V[:, 2] < zcut).any() else np.zeros(2)
    sel = V[:, 2] < zcut
    t = np.clip((zcut - V[sel, 2]) / max(zcut, 1e-9), 0, 1)
    s = 1 + (fb - 1) * t
    V[sel, 0] = c[0] + (V[sel, 0] - c[0]) * s
    V[sel, 1] = c[1] + (V[sel, 1] - c[1]) * s
    mm = trimesh.Trimesh(V, mm.faces, process=False)
    mm.apply_translation([0, 0, -mm.bounds[0][2]])
    return mm


def taper_heuristic(m):
    H = float(m.extents[2]); zcut = BASE_FRAC * H

    def area(z):
        poly, _ = hull_at(m, z)
        if poly is None:
            return None
        try:
            return float(ConvexHull(poly).volume)
        except Exception:
            return None
    a1, a2, ac = area(zcut + 0.06 * H), area(zcut + 0.16 * H), area(zcut)
    if a1 is None or a2 is None or ac is None or a1 <= 0:
        return None
    w1, w2, wc = math.sqrt(a1), math.sqrt(a2), math.sqrt(max(ac, 1e-12))
    slope = (w1 - w2) / (0.10 * H)
    fb = float(np.clip((w1 - slope * (zcut + 0.06 * H)) / max(wc, 1e-9), 0.3, 1.2))
    return band_scale(m, zcut, fb)


def upper_part(m, zcut):
    try:
        up = m.slice_plane([0, 0, zcut], [0, 0, 1], cap=True)
        if up is None or len(up.vertices) < 4 or len(up.faces) < 4:
            return None
        return up
    except Exception:
        return None


def cyl(r, z0, z1, cx, cy):
    c = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=16)
    c.apply_translation([cx, cy, (z0 + z1) / 2])
    return c


def structural(m, kind):
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    up = upper_part(m, zcut)
    poly, c = hull_at(m, zcut)
    if up is None or poly is None:
        return None
    W = float(max(m.extents[0], m.extents[1]))
    z1 = zcut + 0.01 * H
    parts = [up]
    if kind == 'legs4':
        pts = poly - c
        cov = pts.T @ pts
        w, ev = np.linalg.eigh(cov)
        R = ev
        q = pts @ R
        r = 0.06 * W
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = np.array([sx * (q[:, 0].max() - r) if sx > 0 else sx * (abs(q[:, 0].min()) - r),
                                   sy * (q[:, 1].max() - r) if sy > 0 else sy * (abs(q[:, 1].min()) - r)])
                xy = corner @ R.T + c
                parts.append(cyl(r, 0, z1, xy[0], xy[1]))
    elif kind == 'rim8':
        r = 0.03 * W
        n = len(poly)
        idxs = np.linspace(0, n, 8, endpoint=False).astype(int) % n
        for i in idxs:
            xy = c + (poly[i] - c) * 0.92
            parts.append(cyl(r, 0, z1, xy[0], xy[1]))
    elif kind == 'pedestal':
        parts.append(cyl(0.22 * W, 0, z1, c[0], c[1]))
    mm = trimesh.util.concatenate(parts)
    mm.apply_translation([0, 0, -mm.bounds[0][2]])
    return mm


def build(m, name):
    H = float(m.extents[2]); zcut = BASE_FRAC * H
    if name == 'raw':
        return m.copy()
    if name == 'taper':
        return taper_heuristic(m)
    if name == 'shrink60':
        return band_scale(m, zcut, 0.6)
    if name == 'shrink40':
        return band_scale(m, zcut, 0.4)
    if name == 'flare130':
        return band_scale(m, zcut, 1.3)
    return structural(m, name)

# ---------- 폭 측정 ----------

def width_at(m, z, dz=0.012):
    """z 근방 단면 hull의 최대 직경 (회전 불변)."""
    poly, _ = hull_at(m, z, dz)
    if poly is None:
        return None
    d = poly[:, None, :] - poly[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def cand_base_ratio(mc):
    """후보의 받침폭 비율 r_cand = w(바닥 band) / w(cut 위 몸통)."""
    H = float(mc.extents[2]); zcut = BASE_FRAC * H
    w_cut = width_at(mc, zcut + 0.04 * H) or width_at(mc, zcut + 0.08 * H)
    w_bot = width_at(mc, 0.02 * H) or width_at(mc, 0.04 * H)
    if not w_cut or not w_bot:
        return None
    return w_bot / w_cut


def image_base_ratio(img_path, base_frac=BASE_FRAC):
    """B 입력에서 가시 실루엣 하단 폭 추세 → 지면 외삽 비율 r_pred = w(ground)/w(cut)."""
    try:
        import imageio.v2 as iio
        im = iio.imread(img_path)
    except Exception:
        return None
    if im.ndim == 3:
        fg = (im[:, :, :3] < 250).any(axis=2)
    else:
        fg = im < 250
    rows = np.where(fg.any(axis=1))[0]
    if len(rows) < 12:
        return None
    y0, y1 = rows.min(), rows.max()          # y1 = 가림 경계 (하단 band는 흰색)
    Hvis = y1 - y0 + 1
    Hfull = Hvis / (1 - base_frac)
    ygnd = y0 + Hfull - 1
    w = {}
    for y in range(y0, y1 + 1):
        cs = np.where(fg[y])[0]
        if len(cs):
            w[y] = cs.max() - cs.min() + 1
    nfit = max(8, int(0.18 * Hvis))
    ys = [y for y in range(y1 - nfit + 1, y1 - 1) if y in w]  # 경계 마지막 2행은 앨리어싱 제외
    if len(ys) < 5:
        return None
    A = np.polyfit(ys, [w[y] for y in ys], 1)
    w_gnd = np.polyval(A, ygnd)
    w_cut = float(np.median([w[y] for y in ys[-5:]]))
    if w_cut <= 1:
        return None
    return float(np.clip(w_gnd / w_cut, 0.2, 1.6))

# ---------- 특징 계산 (캐시) ----------

def compute_features():
    feats = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for DS in ['gso', 'abo', 'legged', 'toys4k']:
        cp = f'{ROOT}/runs/p2_candidates_{DS}.json'
        if not os.path.exists(cp):
            continue
        cand = json.load(open(cp))
        bench = f'{ROOT}/runs/{"gso_bench" if DS == "gso" else DS + "_bench"}'
        feats.setdefault(DS, {})
        todo = [n for n in cand if n not in feats[DS]]
        for i, n in enumerate(todo):
            row = {'r_pred': image_base_ratio(f'{bench}/{n}/inputs/B_base_occluded.png'),
                   'r_cand': {}}
            mB = load_norm(f'{bench}/{n}/recon/2/mesh.obj')
            if mB is not None:
                for cn in CANDS:
                    if not (cand[n].get(cn) or {}).get('built'):
                        continue
                    try:
                        mc = build(mB, cn)
                        row['r_cand'][cn] = cand_base_ratio(mc) if mc is not None else None
                    except Exception:
                        row['r_cand'][cn] = None
            feats[DS][n] = row
            if (i + 1) % 10 == 0:
                json.dump(feats, open(CACHE, 'w'))
                print(f'{DS} features {i + 1}/{len(todo)}', flush=True)
        json.dump(feats, open(CACHE, 'w'))
        print(f'{DS} features done ({len(feats[DS])})', flush=True)
    return feats

# ---------- 선택 규칙 ----------

def metrics(rows):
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


def img_term(feat, cn):
    """|r_cand - r_pred|; 증거 없으면 중립값 0 (v1로 자연 강등)."""
    if feat is None:
        return 0.0
    rp = feat.get('r_pred')
    rc = (feat.get('r_cand') or {}).get(cn)
    if rp is None or rc is None:
        return 0.0
    return abs(min(rc, 2.5) - rp)


def run_rules(lam, feats):
    out = {}
    for DS in ['gso', 'abo', 'legged', 'toys4k']:
        cp = f'{ROOT}/runs/p2_candidates_{DS}.json'
        if not os.path.exists(cp):
            continue
        cand = json.load(open(cp))
        GT = json.load(open(f'{ROOT}/runs/{DS}_eval.json'))['per_object']
        names = [n for n in cand if n in GT and GT[n].get('gt') and GT[n]['gt']['thr_idx'] is not None]
        if not names:
            continue
        res, picks = {}, {}
        for rule in ['prior', 'prior_v2', 'prior_v2b']:
            rows, pk = [], {}
            for n in names:
                others = [m for m in names if m != n]
                med_t = float(np.median([GT[m]['gt']['thr_idx'] for m in others]))
                med_m = float(np.median([GT[m]['gt']['margin'] for m in others
                                         if GT[m]['gt'].get('margin') is not None]))
                cs = [(cn, cand[n][cn]) for cn in CANDS if valid(cand[n].get(cn))]
                if not cs:
                    continue
                feat = feats.get(DS, {}).get(n)

                def score(x):
                    cn, c = x
                    s = abs(c['thr_idx'] - med_t) / NLEV
                    if rule != 'prior_v2b':
                        s += abs((c['margin'] if c['margin'] is not None else 9) - med_m)
                    if rule != 'prior':
                        s += lam * img_term(feat, cn)
                    return s
                best = min(cs, key=score)
                pk[n] = best[0]
                rows.append((GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin'),
                             best[1]['thr_idx'], best[1]['margin']))
            res[rule] = metrics(rows)
            picks[rule] = pk
        # oracle 재계산 (신규 데이터셋 대비, p2_select.py와 동일 규칙)
        rows = []
        for n in names:
            gt_t, gt_m = GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin')
            cs = [(cn, cand[n][cn]) for cn in CANDS if valid(cand[n].get(cn))]
            if not cs:
                continue
            best = min(cs, key=lambda x: (abs(x[1]['thr_idx'] - gt_t),
                                          abs((x[1]['margin'] or 9) - (gt_m or 0))))
            rows.append((gt_t, gt_m, best[1]['thr_idx'], best[1]['margin']))
        res['oracle'] = metrics(rows)
        for cn in ['raw']:
            rows = [(GT[n]['gt']['thr_idx'], GT[n]['gt'].get('margin'),
                     cand[n][cn]['thr_idx'], cand[n][cn]['margin'])
                    for n in names if valid(cand[n].get(cn))]
            res[f'fixed:{cn}'] = metrics(rows)

        def dist(pk):
            d = {}
            for v in pk.values():
                d[v] = d.get(v, 0) + 1
            return dict(sorted(d.items(), key=lambda x: -x[1]))
        out[DS] = {'metrics': res,
                   'picks_dist': {r: dist(picks[r]) for r in picks},
                   'picks_per_object': picks}
    return out


feats = compute_features()

if len(sys.argv) > 1 and sys.argv[1] == 'lam_sweep':
    for lam in [0.25, 0.5, 1.0, 2.0]:
        out = run_rules(lam, feats)
        print(f'\n##### LAM={lam}')
        for DS in out:
            m = out[DS]['metrics']
            print(f'{DS:<8}', {k: v for k, v in m.items() if v})
    sys.exit(0)

out = run_rules(LAM, feats)
for DS in out:
    print(f'\n=== {DS.upper()} (LAM={LAM}) ===')
    print(f'{"rule":<12}{"thr_mm":>8}{"over%":>8}{"under_n":>9}')
    for k, v in out[DS]['metrics'].items():
        if v:
            print(f'{k:<12}{v["thr_mismatch"]:>8}{v["over_stable_pct"]:>8}{v["under_stable_n"]:>9}')
    for r in ['prior_v2', 'prior_v2b']:
        print(f'{r} picks:', out[DS]['picks_dist'][r])
out['_config'] = {'lam': LAM, 'img_term': '|r_cand - r_pred|, r=w(bottom)/w(cut)',
                  'r_pred': 'B 입력 가시 실루엣 하단 18% 폭 선형외삽/지면, clip [0.2,1.6]'}
json.dump(out, open(f'{ROOT}/runs/p2_select_v2.json', 'w'), indent=1)
print('\nDONE_P2_SELECT_V2')
