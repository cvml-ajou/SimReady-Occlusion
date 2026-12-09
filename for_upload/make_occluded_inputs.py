#!/usr/bin/env python3
"""
make_occluded_inputs.py — support(받침) 가림 vs 윗부분 가림, '가려진 면적은 동일'한
matched-pair 입력 2장을 만든다. (occlusion 프로젝트 핵심 설계: total visibility 통제)

segmented 방식: occluder 영역을 흰색으로 지워 '진짜 빠진 영역'으로 백본에 줌.
(occluder를 회색박스로 남기면 백본이 3D로 환각해 융합 -> 그래서 흰색 마스킹)

출력:
  <out>/A_top_occluded.png   : 윗부분 band 제거
  <out>/B_base_occluded.png  : 받침(하단) band 제거  <-- 이게 문제 케이스
  <out>/orig_cutout.png      : 배경 제거 원본(참고)
usage:
  python make_occluded_inputs.py --image examples/horse.png --out inputs_horse
"""
# UPLOAD_ONLY: execution intentionally disabled in this submission copy.
raise RuntimeError("UPLOAD_ONLY: execution intentionally disabled.")

import argparse, os
import numpy as np
from PIL import Image
import rembg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base_frac', type=float, default=0.22, help='하단 band 높이 비율(받침)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    img = Image.open(args.image).convert('RGB')
    arr = np.array(img)
    # 배경 제거 -> alpha mask
    cut = rembg.remove(img)
    alpha = np.array(cut)[:, :, 3]
    fg = alpha > 128
    ys, xs = np.where(fg)
    y0, y1 = ys.min(), ys.max()
    H = y1 - y0 + 1

    # 흰 배경 위에 전경만
    white = np.full_like(arr, 255)
    base_canvas = np.where(fg[:, :, None], arr, white).astype(np.uint8)
    Image.fromarray(base_canvas).save(os.path.join(args.out, 'orig_cutout.png'))

    # 받침 band: 하단 base_frac
    base_y = int(y1 - args.base_frac * H)
    base_band = fg.copy()
    base_band[:base_y, :] = False
    base_area = int(base_band.sum())

    # 윗부분 band: 같은 전경 픽셀 수가 되도록 위에서부터 행을 누적
    top_band = np.zeros_like(fg)
    acc = 0
    for y in range(y0, y1 + 1):
        row = fg[y].copy()
        n = int(row.sum())
        if acc + n > base_area and acc > 0:
            # 이 행 일부만 채워 면적 맞춤
            need = base_area - acc
            cols = np.where(row)[0]
            row_mask = np.zeros_like(row)
            row_mask[cols[:need]] = True
            top_band[y] = row_mask
            acc += need
            break
        top_band[y] = row
        acc += n
        if acc >= base_area:
            break
    top_area = int(top_band.sum())

    A = base_canvas.copy(); A[top_band] = 255   # 윗부분 제거
    B = base_canvas.copy(); B[base_band] = 255  # 받침 제거
    Image.fromarray(A).save(os.path.join(args.out, 'A_top_occluded.png'))
    Image.fromarray(B).save(os.path.join(args.out, 'B_base_occluded.png'))

    print(f'fg bbox h={H}px  base_area={base_area}px  top_area={top_area}px  '
          f'(matched diff={abs(base_area-top_area)}px)')
    print(f'saved A_top_occluded.png / B_base_occluded.png / orig_cutout.png in {args.out}')


if __name__ == '__main__':
    main()
