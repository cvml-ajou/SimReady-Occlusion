# SimReady-Occlusion

**When Hiding the Support Region Breaks Image-to-3D Reconstruction in Simulation**

Single-image 3D reconstruction models now produce visually convincing objects even from partially occluded inputs. This project asks a narrower, physically motivated question: if the same amount of an object is hidden, does hiding its *support region* (the base or load-bearing geometry) make the reconstructed asset behave differently from the real object once it is placed in a physics simulator?

We compare matched inputs that hide the same fraction of the object in different places:

| Input | What is hidden |
|---|---|
| `orig` | nothing (unoccluded front view) |
| `A` (top-occluded) | an upper region of the object |
| `B` (base-occluded) | the contact base, i.e. the support region |

Total visibility is held fixed, so only *support visibility* changes. Each reconstruction is settled and pushed in PyBullet and compared with the ground-truth mesh under the same protocol.

This repository contains:

- **Benchmark**: the study uses four ground-truth datasets (Google Scanned Objects, Amazon Berkeley Objects, legged objects from Objaverse, Toys4K; 272 objects in total). Occlusion-controlled inputs and reconstructions are included for the first three. Toys4K assets are not redistributed (see "Datasets"), but its result files are included.
- **Physics evaluation**: static stability margin and push-test topple threshold, measured against the ground truth (over-stable, under-stable, threshold mismatch).
- **Baselines**: TripoSR as the reconstruction backbone and Amodal3R as an amodal-completion baseline.
- **Physics-aware support repair**: sample structural support candidates, score each one in simulation, and select one with a per-object image-consistency term, so the asset behaves like the real object rather than merely standing.
- **Paper sources**: `main.tex`, `references.bib`, `figures/`.

## Repository layout

```
scripts/            data preparation, reconstruction drivers, physics evaluation, support repair, figures
runs/
  gso/ abo/ legged/                ground-truth source assets (third-party, see "Datasets")
  toys4k_ids.txt                   Toys4K object IDs (assets not included, see "Datasets")
  gso_bench/ abo_bench/ legged_bench/
                    one folder per object:
                      gt.obj                normalized ground-truth mesh
                      input.png             unoccluded front view
                      inputs/               matched A/B occluded inputs
                      recon/{0,1,2}/        TripoSR reconstructions of orig / A / B
                      inputs_f010/, inputs_f040/, recon_f010/, recon_f040/   occlusion-strength sweep (GSO)
                      recon_amodal3r/       Amodal3R baseline (GSO)
  *_curation.json, *_meta.json     curation records and source mappings
  *_eval.json, method_v0.json, p2_*.json   results (see below)
TripoSR/            third-party: TripoSR (MIT License)
Amodal3R/           third-party: Amodal3R (S-Lab License 1.0, non-commercial)
figures/            paper figures
for_upload/         copies of three core scripts prepared for software registration (execution disabled)
main.tex, references.bib           paper sources (LaTeX)
```

### Result files (`runs/`)

| File | Contents |
|---|---|
| `gso_eval.json` | main GSO benchmark (orig / A / B) |
| `gso_sweep_eval.json` | occlusion-strength sweep (base fraction 0.10 / 0.25 / 0.40) |
| `gso_precarious_eval.json` | precarious subset (lowest third of GT stability margin) under stronger pushes |
| `abo_eval.json`, `legged_eval.json`, `toys4k_eval.json` | the other three datasets |
| `amodal3r_eval.json` | Amodal3R baseline on GSO |
| `method_v0.json` | geometric post-hoc correction (control; negative result) |
| `p2_candidates_{gso,abo,legged,toys4k}.json` | physics scores of every support candidate per object |
| `p2_select.json`, `p2_select_v2.json`, `p2_img_features.json` | support-repair selection results and image-consistency features |

## Setup

Tested on Linux with CUDA 12.2. A GPU is needed only for reconstruction (TripoSR, Amodal3R). Physics evaluation and support repair run on CPU.

Two conda environments are used.

```bash
# 1) sim-occ: TripoSR, rendering and PyBullet
#    Edit the conda path and CUDA_HOME at the top of the script first.
bash scripts/setup_env.sh
conda run -n sim-occ pip install trimesh scipy fast_simplification objaverse mapbox_earcut rtree

# 2) amodal3r: Amodal3R baseline only
conda create -n amodal3r python=3.10
bash scripts/install_amodal3r_v2.sh
```

The scripts set an absolute `ROOT` path near the top of each file (pipeline drivers also set `PY`, the `sim-occ` interpreter). Point them to your clone and environment before running.

## Usage

Reconstructions for GSO, ABO and the legged objects, and the result files for all four datasets, are included in `runs/`, so steps 2 and 3 can be run directly without a GPU for those three datasets. Toys4K needs its benchmark built first (step 1).

**1. Build the benchmark** (GPU for TripoSR; re-running regenerates the reconstructions from scratch)

```bash
python scripts/download_gso.py              # Google Scanned Objects
python scripts/prep_gso.py                  # curation (drop test) + front-view rendering
python scripts/run_gso_bench.py             # matched A/B inputs + TripoSR reconstructions
python scripts/run_gso_sweep.py             # occlusion-strength sweep (base fraction 0.10 / 0.40)

python scripts/download_legged.py && python scripts/legged_pipeline.py   # Objaverse legged objects
python scripts/abo_pipeline.py              # ABO (GLB files in runs/abo)
python scripts/toys4k_pipeline.py           # Toys4K (PLY meshes in runs/toys4k, obtained separately; see "Datasets")

conda run -n amodal3r python scripts/run_amodal3r_bench.py              # Amodal3R baseline
```

**2. Physics evaluation** (CPU)

```bash
python scripts/eval_gso.py
python scripts/eval_bench.py abo_bench      # or legged_bench (toys4k_bench after step 1)
python scripts/eval_gso_sweep.py
python scripts/eval_precarious_strongpush.py
python scripts/eval_amodal3r.py
```

**3. Physics-aware support repair** (CPU)

```bash
python scripts/p2_sample.py gso             # gso | abo | legged | toys4k (after step 1): generate and score candidates
python scripts/p2_select.py                 # selection rules (v1)
python scripts/p2_select_v2.py              # image-consistency selection (v2); add `lam_sweep` to sweep lambda
```

**4. Figures**: `python scripts/make_paper_figs.py`

### Evaluation protocol

All numbers in `runs/*.json` use the settings below. Changing them makes results incomparable.

- Mesh normalization: center, scale the maximum extent to 0.18, place the bottom at z = 0.
- Collision: V-HACD convex decomposition (resolution 80000, at most 64 vertices per hull).
- Simulation: PyBullet (DIRECT), dt = 1/480, mass 0.2, lateral friction 1.0, linear / angular damping 0.05 / 0.15, contact stiffness / damping 8000 / 400, 960 settle steps, 480 steps after each push.
- Push test: lateral impulses `[0.05, 0.1, 0.2, 0.4, 0.8, 1.6]` applied 0.4 h above the center of mass; toppled if tilt > 35°.
- Static margin: signed distance from the center of mass to the convex hull of the bottom band (0.02 H), normalized by half the larger xy extent.
- Metrics against the ground truth: threshold mismatch, over-stable (margin > GT + 0.05), under-stable (threshold < GT threshold).
- Occlusion: matched visibility, base fraction 0.25 (0.10 / 0.40 in the sweep), occluded pixels set to white.

## Datasets

The ground-truth assets in `runs/` come from public datasets and remain under their original licenses. Derived data (renders, occluded inputs, reconstructions in `*_bench/`) follow the license of the source asset.

| Folder | Source | License |
|---|---|---|
| `runs/gso/` | Google Scanned Objects (ICRA 2022), downloaded from Gazebo Fuel by `scripts/download_gso.py` | CC BY 4.0 |
| `runs/abo/` | [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | CC BY-NC 4.0 |
| `runs/legged/` | [Objaverse](https://objaverse.allenai.org/) (LVIS-annotated subset) | ODC-By 1.0; each object keeps its own Creative Commons license (look up by UID in `runs/legged_meta.json`) |
| `runs/toys4k/` (not included) | Toys4K ("Using Shape to Categorize: Low-Shot Learning with an Explicit Shape Bias", CVPR 2021), [access by request](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k) | each object keeps its own Creative Commons license (from CC0 to CC BY-NC-SA) |

Toys4K is distributed by its authors through an access request, and its objects carry mixed per-object licenses. This repository therefore does not include the Toys4K meshes or the benchmark files built from them (`runs/toys4k/`, `runs/toys4k_bench/`). The result files (`toys4k_eval.json`, `p2_candidates_toys4k.json`, `toys4k_curation.json`) are included. To rebuild the Toys4K benchmark:

1. Request access to Toys4K from its authors and accept their terms of use.
2. Convert each object listed in `runs/toys4k_ids.txt` to a PLY mesh at `runs/toys4k/<id>.ply`.
3. Run `python scripts/toys4k_pipeline.py`.

## License

- Code written for this project (`scripts/`, `for_upload/`) is released under the [Apache License 2.0](LICENSE). Copyright 2026 cvml-ajou.
- `TripoSR/` is a copy of [TripoSR](https://github.com/VAST-AI-Research/TripoSR) under the MIT License (`TripoSR/LICENSE`).
- `Amodal3R/` is a copy of [Amodal3R](https://sm0kywu.github.io/Amodal3R/) under the S-Lab License 1.0, which permits non-commercial use only (`Amodal3R/LICENSE.txt`).
- Datasets in `runs/` keep their original licenses (see "Datasets").

## Acknowledgment

This research was supported by the "Advanced GPU Utilization Support Program" funded by the Government of the Republic of Korea (Ministry of Science and ICT).

이 성과는 정부(과학기술정보통신부)의 재원으로 "첨단 GPU 활용 지원 사업"으로 지원받아 수행된 연구임.

## Citation

A paper describing this work is in preparation. Citation information will be added when it is published.
