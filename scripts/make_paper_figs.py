#!/usr/bin/env python3
"""01 논문용 정성 figure 일괄 생성 -> support_frame_post-refinement/figures/
 1 fourdatasets_examples.png : 4행(데이터셋) x 5열 [input | B가림 | GT | orig recon | B recon]
 2 abo_breakage.png          : ABO under-stable 3행 x 4열 [input | B가림 | GT | B recon] + thr 라벨
 3 p2_candidates_grid.png    : ABO 1물체 후보 8종 렌더 (2x4) + thr/margin 라벨
 4 p2_before_after.png       : 4물체 x 3열 [GT | B raw | prior 선택] + pick/thr 라벨
 5 p2_metrics.png            : 규칙별 thr mismatch 막대 + prior pick 분포
전부 정적 렌더(pybullet TINY), 흰 배경."""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw

ROOT = '/ssd/shpark/01_sim-occ'
FIG = f'{ROOT}/support_frame_post-refinement/figures'
os.makedirs(FIG, exist_ok=True)

# p2_sample.py의 빌더/로더 재사용 (메인 루프 전까지만 exec)
sys.argv = ['p2', 'gso']
src = open(f'{ROOT}/scripts/p2_sample.py').read().split('res = json.load')[0]
G = {'__name__': 'fig'}
exec(compile(src, 'p2src', 'exec'), G)
load_norm, build = G['load_norm'], G['build']
import pybullet as p

CELL = 300


def render(m, color, yaw=38, pitch=-14):
    """정규화된 mesh 1개 정적 렌더 (흰 배경)."""
    import tempfile, shutil
    td = tempfile.mkdtemp(prefix='fig_')
    cid = None
    try:
        import trimesh as _tm
        bare = _tm.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)  # 재질 제거(검정 텍스처 방지)
        objp = f'{td}/m.obj'; bare.export(objp)
        cid = p.connect(p.DIRECT)
        vs = p.createVisualShape(p.GEOM_MESH, fileName=objp, rgbaColor=color)
        p.createMultiBody(0, -1, vs, [0, 0, 0])
        c = [0, 0, float(m.extents[2]) / 2]
        v = p.computeViewMatrixFromYawPitchRoll(c, 0.34, yaw, pitch, 0, 2)
        pr = p.computeProjectionMatrixFOV(40, 1.0, 0.01, 10)
        img = np.reshape(p.getCameraImage(CELL, CELL, v, pr, renderer=p.ER_TINY_RENDERER)[2],
                         (CELL, CELL, 4))[:, :, :3].astype(np.uint8)
        return Image.fromarray(img)
    finally:
        try:
            if cid is not None:
                p.disconnect()
        except Exception:
            pass
        shutil.rmtree(td, ignore_errors=True)


def cell_img(path):
    im = Image.open(path).convert('RGB'); im.thumbnail((CELL, CELL))
    cv = Image.new('RGB', (CELL, CELL), 'white')
    cv.paste(im, ((CELL - im.width) // 2, (CELL - im.height) // 2))
    return cv


def grid(cells, ncol, col_titles=None, row_titles=None, sub=None, tm=34, lm=0, sh=22):
    """cells: 행우선 PIL 리스트. sub: 셀별 하단 라벨."""
    nrow = (len(cells) + ncol - 1) // ncol
    lm = 120 if row_titles else 0
    H1 = CELL + (sh if sub else 0)
    W, H = lm + ncol * CELL, tm + nrow * H1
    cv = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(cv)
    for i, im in enumerate(cells):
        r, c = divmod(i, ncol)
        cv.paste(im, (lm + c * CELL, tm + r * H1))
        if sub and sub[i]:
            d.text((lm + c * CELL + 6, tm + r * H1 + CELL + 3), sub[i], fill='black')
    if col_titles:
        for c, t in enumerate(col_titles):
            d.text((lm + c * CELL + CELL // 2 - 4 * len(t), 10), t, fill='black')
    if row_titles:
        for r, t in enumerate(row_titles):
            d.multiline_text((8, tm + r * H1 + CELL // 2 - 12), t, fill='black')
    return cv


BENCH = {'gso': 'gso_bench', 'abo': 'abo_bench', 'legged': 'legged_bench', 'toys4k': 'toys4k_bench'}
EV = {ds: json.load(open(f'{ROOT}/runs/{ds}_eval.json'))['per_object'] for ds in BENCH}
GRAY = [0.55, 0.55, 0.6, 1]; GREEN = [0.4, 0.7, 0.45, 1]; RED = [0.9, 0.5, 0.4, 1]


def ok(ds, n):
    e = EV[ds][n]
    return (e.get('gt') and e['gt']['thr_idx'] is not None and e.get('B_base')
            and e['B_base']['thr_idx'] is not None and e.get('orig')
            and os.path.exists(f'{ROOT}/runs/{BENCH[ds]}/{n}/recon/2/mesh.obj')
            and os.path.exists(f'{ROOT}/runs/{BENCH[ds]}/{n}/recon/0/mesh.obj'))


# ---------- 1. four-dataset examples ----------
def pick_repr(ds):
    ns = [n for n in EV[ds] if ok(ds, n)]
    if ds == 'gso':   # 과안정 대표: margin 갭 최대
        return max(ns, key=lambda n: (EV[ds][n]['B_base'].get('margin') or -9) - (EV[ds][n]['gt'].get('margin') or 0))
    return max(ns, key=lambda n: EV[ds][n]['gt']['thr_idx'] - EV[ds][n]['B_base']['thr_idx'])


cells, subs = [], []
rows = []
for ds in ['gso', 'abo', 'legged', 'toys4k']:
    n = pick_repr(ds)
    rows.append(f'{ds}\n{n[:16]}')
    d = f'{ROOT}/runs/{BENCH[ds]}/{n}'
    e = EV[ds][n]
    cells += [cell_img(f'{d}/inputs/orig_cutout.png'), cell_img(f'{d}/inputs/B_base_occluded.png'),
              render(load_norm(f'{d}/gt.obj'), GRAY),
              render(load_norm(f'{d}/recon/0/mesh.obj'), GREEN),
              render(load_norm(f'{d}/recon/2/mesh.obj'), RED)]
    subs += ['', '', f"thr={e['gt']['thr_idx']} m={e['gt'].get('margin', 0):.2f}",
             f"thr={e['orig']['thr_idx']}",
             f"thr={e['B_base']['thr_idx']} m={(e['B_base'].get('margin') or 0):.2f}"]
    print('fig1 row', ds, n, flush=True)
grid(cells, 5, ['input', 'B (base-occluded)', 'GT', 'recon(orig)', 'recon(B)'],
     rows, subs).save(f'{FIG}/fourdatasets_examples.png')
print('fig1 saved', flush=True)

# ---------- 2. ABO breakage (under-stable 상위 3) ----------
ns = sorted([n for n in EV['abo'] if ok('abo', n)],
            key=lambda n: EV['abo'][n]['B_base']['thr_idx'] - EV['abo'][n]['gt']['thr_idx'])[:3]
cells, subs, rows = [], [], []
for n in ns:
    d = f'{ROOT}/runs/abo_bench/{n}'; e = EV['abo'][n]
    rows.append(n[:18])
    cells += [cell_img(f'{d}/inputs/orig_cutout.png'), cell_img(f'{d}/inputs/B_base_occluded.png'),
              render(load_norm(f'{d}/gt.obj'), GRAY), render(load_norm(f'{d}/recon/2/mesh.obj'), RED)]
    subs += ['', '', f"GT thr={e['gt']['thr_idx']}", f"B thr={e['B_base']['thr_idx']}"]
    print('fig2 row', n, flush=True)
grid(cells, 4, ['input', 'B (base-occluded)', 'GT', 'recon(B)'], rows, subs).save(f'{FIG}/abo_breakage.png')
print('fig2 saved', flush=True)

# ---------- 3. 후보 8종 grid (ABO 대표 1물체) ----------
P2A = json.load(open(f'{ROOT}/runs/p2_candidates_abo.json'))
SEL = json.load(open(f'{ROOT}/runs/p2_select.json'))
CANDS = G['CANDS']
# prior가 구조 후보를 골랐고 raw가 많이 틀렸던 물체
pri = SEL['abo']['picks_per_object']['prior']
n3 = max((n for n in pri if pri[n] in ('legs4', 'rim8', 'pedestal') and n in P2A and ok('abo', n)
          and P2A[n]['raw']['thr_idx'] is not None
          and P2A[n][pri[n]]['thr_idx'] == EV['abo'][n]['gt']['thr_idx']),   # 선택이 GT thr 회복한 물체만
         key=lambda n: abs(P2A[n]['raw']['thr_idx'] - EV['abo'][n]['gt']['thr_idx']))
mB = load_norm(f'{ROOT}/runs/abo_bench/{n3}/recon/2/mesh.obj')
gt_t = EV['abo'][n3]['gt']['thr_idx']
cells, subs = [], []
for cn in CANDS:
    mc = build(mB, cn)
    r = P2A[n3][cn]
    cells.append(render(mc, RED if cn == 'raw' else [0.45, 0.6, 0.9, 1]) if mc is not None
                 else Image.new('RGB', (CELL, CELL), 'white'))
    subs.append(f"{cn}: thr={r['thr_idx']} m={(r['margin'] or 0):.2f}"
                + (' <- prior' if pri.get(n3) == cn else ''))
    print('fig3', cn, flush=True)
im = grid(cells, 4, None, None, subs, tm=40)
d = ImageDraw.Draw(im); d.text((10, 12), f'{n3}   (GT thr={gt_t})', fill='black')
im.save(f'{FIG}/p2_candidates_grid.png')
print('fig3 saved', flush=True)

# ---------- 4. before/after (prior 선택, GSO 2 + ABO 2) ----------
cells, subs, rows = [], [], []
for ds in ['abo', 'gso']:
    P2 = json.load(open(f'{ROOT}/runs/p2_candidates_{ds}.json'))
    pri = SEL[ds]['picks_per_object']['prior']
    cand_ns = [n for n in pri if pri[n] != 'raw' and n in P2 and ok(ds, n)
               and P2[n]['raw']['thr_idx'] is not None
               and P2[n][pri[n]]['thr_idx'] is not None
               and abs(P2[n][pri[n]]['thr_idx'] - EV[ds][n]['gt']['thr_idx'])
               < abs(P2[n]['raw']['thr_idx'] - EV[ds][n]['gt']['thr_idx'])]
    cand_ns = sorted(cand_ns, key=lambda n: -abs(P2[n]['raw']['thr_idx'] - EV[ds][n]['gt']['thr_idx']))[:2]
    for n in cand_ns:
        e = EV[ds][n]; mB = load_norm(f'{ROOT}/runs/{BENCH[ds]}/{n}/recon/2/mesh.obj')
        mc = build(mB, pri[n])
        rows.append(f'{ds}\n{n[:16]}')
        cells += [render(load_norm(f'{ROOT}/runs/{BENCH[ds]}/{n}/gt.obj'), GRAY),
                  render(mB, RED), render(mc, [0.45, 0.6, 0.9, 1])]
        subs += [f"GT thr={e['gt']['thr_idx']}",
                 f"raw thr={P2[n]['raw']['thr_idx']}",
                 f"{pri[n]} thr={P2[n][pri[n]]['thr_idx']}"]
        print('fig4 row', ds, n, flush=True)
grid(cells, 3, ['GT', 'B recon (raw)', 'P2 selected'], rows, subs).save(f'{FIG}/p2_before_after.png')
print('fig4 saved', flush=True)

# ---------- 5. metrics 차트 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
rules = ['fixed:raw', 'oracle', 'prior']
lbl = ['B raw', 'oracle-select', 'ref-free prior']
x = np.arange(len(rules)); w = 0.35
for i, ds in enumerate(['gso', 'abo']):
    m = SEL[ds]['metrics']
    axes[0].bar(x + (i - 0.5) * w, [m[r]['thr_mismatch'] for r in rules], w, label=ds.upper())
axes[0].set_xticks(x); axes[0].set_xticklabels(lbl); axes[0].set_ylabel('push-threshold mismatch vs GT')
axes[0].legend(); axes[0].set_title('dynamic behavior recovery')
pk = SEL['abo']['prior_picks']; pk2 = SEL['gso']['prior_picks']
keys = sorted(set(pk) | set(pk2), key=lambda k: -(pk.get(k, 0) + pk2.get(k, 0)))
x2 = np.arange(len(keys))
axes[1].bar(x2 - 0.2, [pk2.get(k, 0) for k in keys], 0.4, label='GSO')
axes[1].bar(x2 + 0.2, [pk.get(k, 0) for k in keys], 0.4, label='ABO')
axes[1].set_xticks(x2); axes[1].set_xticklabels(keys, rotation=35, ha='right')
axes[1].set_ylabel('# objects'); axes[1].legend(); axes[1].set_title('reference-free prior picks')
plt.tight_layout(); plt.savefig(f'{FIG}/p2_metrics.png', dpi=150)
print('fig5 saved', flush=True)
print('DONE_PAPER_FIGS', flush=True)
