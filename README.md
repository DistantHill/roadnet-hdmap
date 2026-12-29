# roadnet-hdmap

[![Python](https://img.shields.io/badge/Python-3.11+-1D5B9B.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.1-1F7A5C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-31%20passed-1F7A5C.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B.svg)](LICENSE)

**Crowdsourced lane-level semantic mapping, CUDA GeoTransformer submap alignment, and a procedural 3D roamable intersection benchmark.**  
End-to-end closed loop from real macro SD junction seeds → procedural 3D urban intersections + non-tautological Ackermann traffic + `SE(3)` Z-buffered front camera → **RoadMap (ICRA 2021)**, **Semantic GeoTransformer (CVPR 2022)**, and **Traffic Flow Intersection Topology (IEEE RA-L 2023)**.

<p align="center">
  <img src="docs/media/hero_showcase.gif" width="100%" alt="roadnet-hdmap 3D Crowdsourced HD Mapping Closed-Loop Demo">
</p>

<p align="center">
  <a href="docs/media/hero_showcase.mp4"><b>HD Video (MP4)</b></a> ·
  <a href="outputs/scene4_sd3d/sd3d_roam_viewer.html"><b>Offline Interactive 3D WebGL Viewer (zero CDN)</b></a> ·
  <a href="outputs/scene4_sd3d/sd3d_metrics_summary.json"><b>Full Metrics JSON</b></a>
</p>

---

## Quick Start

```bash
# 1. Clone & install into an isolated environment (Python 3.11 recommended)
git clone https://github.com/DistantHill/roadnet-hdmap.git && cd roadnet-hdmap
bash scripts/create_dedicated_venv.sh   # or: uv venv && uv pip install -r requirements.txt && uv pip install -e . --no-deps

# 2. Verify all unit & integration tests (31 passed on CUDA env; 25 passed / 6 skipped CPU-only)
.venv/bin/python -m pytest tests -q

# 3. Run standalone demos (CPU-ready; Demo 2 & Demo 4 automatically accelerate on CUDA)
.venv/bin/python demos/demo1_intersection_topology.py        # Intersection polygon, 3m MeanShift, A_mn & Medoid U-turn
.venv/bin/python demos/demo2_cloud_alignment.py              # Semantic GeoTransformer submap alignment
.venv/bin/python demos/demo3_roadmap_ipm_compression.py      # 12x8m IPM, 220m canyon PGO & RETR_CCOMP compression
.venv/bin/python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

Open [`outputs/scene4_sd3d/sd3d_roam_viewer.html`](outputs/scene4_sd3d/sd3d_roam_viewer.html) directly in any browser (zero external URLs) to orbit J1/J2/J3 in 3D, toggle construction cones & yellow diversion markings, or replay first-person Ackermann ego drives.

> **Pretrained weights note:** Optional CUDA checkpoints (`*.pt`) are excluded from git; pass `--ckpt <path>` to Demo 2/4 or run Demo 2 training on any 4 GB+ CUDA GPU (`268.5 MiB` peak inference VRAM).

---

## Key Benchmark Results (`SD → 3D → L2` Closed Loop)

All L2 algorithms consume **rendered `SE(3)` Z-buffered front-camera RGB/semantic frames** (with lead-vehicle & 3D cone occlusion masking) and **kinematic Ackermann trajectories** (`L=2.8 m`, `δ ≤ 33°`, `R_min=4.312 m`) — zero pre-baked Bezier rails.

| Module / Scenario | Baseline | Ours (`roadnet-hdmap`) | Takeaway |
|---|---:|---:|---|
| **J2 220m Canyon PGO** (`213.8 m`, `76` blackout frames) | `4.473 m` odom RMSE | **`0.974 m`** PGO RMSE | `-78.2%` canyon drift; max `10.12 → 1.49 m` |
| **J2 `RETR_CCOMP` Map Compression** | `240.9 KB` f32 cloud | **`12.17 KB/km`** (`90.4×`) | `119` contours / `57` holes; EKF lat err `0.636 m` |
| **J3 Construction Lane-Redraw** (`k≥21` cones + yellow line) | `46.2%` obsolete (static) | **`0.0%`** obsolete (`decay=0.45`) | 5-class voting (incl. `GROUND`) clears by pass 11; new line `99.6%` |
| **J1 Submap Alignment** (`±2.5 m / ±15°`, `54` 4-class submaps) | Raw GPS `3.7%` / ICP `66.7%` | **`94.4%`** `RR@0.5m/5°` | Zero-shot GTX 1650 CUDA: **`2.1 cm`**, **`0.019°`**, `268.5 MiB` |
| **J1 Emergent Bulb U-Turn** (`5.3 m` inner-to-inner chord) | Rule semicircle `1.857 m` ADE | **`0.055 m`** Medoid ADE | **`34×` lower ADE**; preserves `9.09 m` outward swing |
| **Sweep B GPS Drift** (`±0.8 m → ±4.5 m / ±28°`) | ICP `93.2% → 25.0%` RR | **`88.6% → 84.1%`** RR | Near-flat recall across extreme non-RTK drift |
| **Sweep C Illegal + Redraw** (`0% → 20%` violations) | Vanilla `P: 100 → 50.0%` | **`P: 100 → 66.7%`** (`F1: 80.0%`) | Heading MeanShift + support + time decay |

<p align="center">
  <img src="docs/figures/fig_p2_1_sd_to_3d_procedural_roam.png" width="100%" alt="Real L1 SD Seed to Procedural 3D Scene and Consistent Front-Camera Sensor">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_3_geotrans_ackermann_topology.png" width="100%" alt="CUDA GeoTransformer Alignment, Heading MeanShift Topology and Emergent Ackermann Bulb U-Turn">
</p>

---

## Architecture & Repository Layout

```text
src/crowdsourced_map/
├── on_vehicle/          # Paper 1: 12x8m IPM, 0.1m 5-class voxel voting, RETR_CCOMP, PGO, Semantic ICP+EKF
├── cloud_alignment/     # Paper 2 Sec III-B: Semantic GeoTransformer (CUDA), FPFH+RANSAC, Open3D ICP
├── topology/            # Paper 2 Sec III-C: Intersection Polygon, Heading MeanShift, A_mn, Medoid
├── sd3d_benchmark/      # L1 SD seeds -> Procedural 3D lofting, Ackermann traffic, SE(3) Z-buf camera, GLB/WebGL
├── datasets/            # Synthetic scenes & Argoverse-2 / OpenLane-V2 / SinD loader adapters
└── evaluation/          # 5m ADE/MDE, topology Precision/Recall/F1, KB/km
demos/                   # demo1..demo4 runnable end-to-end entrypoints
docs/media/              # hero_showcase.gif & hero_showcase.mp4
outputs/scene4_sd3d/     # Pre-exported J1/J2/J3 .glb meshes, offline WebGL viewer & metrics JSON
```

**Roadmap:** Photorealistic UE4 extension via pre-baked CARLA `Town05 / Town10HD` semantic assets + OpenDRIVE ground truth (avoiding unbaked OpenDRIVE Standalone semantic tags).

## References

- Qin et al., *RoadMap: A Light-Weight Semantic Map for Visual Localization towards Autonomous Driving*, **ICRA 2021** (`arXiv:2106.02527`).
- Qin et al., *Geometric Transformer for Fast and Robust Point Cloud Registration*, **CVPR 2022**.
- Qin et al., *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario*, **IEEE RA-L 2023**.
