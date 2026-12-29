# roadnet-hdmap

[![Python](https://img.shields.io/badge/Python-3.11+-1D5B9B.svg)](https://www.python.org/)
[![C++20](https://img.shields.io/badge/L1%20Engine-C++20%20%7C%20144×%20DBSCAN-1D5B9B.svg)](#01-l1-macro-engine-raw-freight-gps--intersection-detection--continuous-clip-sd-map)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.1-1F7A5C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-31%20passed-1F7A5C.svg)](#3-quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B.svg)](LICENSE)

**Unified L1 Macro SD-Map (C++20 Geometric Engine) & L2 Lane-Level 3D Semantic HD-Map Crowdsourcing System.**  
End-to-end closed loop from noisy raw freight GPS → **L1 C++20 `Refine / Detect / Clip / Fit / Network` SD-Map (`844.2 km`, `F1 = 0.930`)** → **Procedural SD-to-3D Roamable Benchmark** → **L2-A BEV Contour Semantic Mapping & Localization** and **L2-B Cloud `SE(2)` Submap Alignment & Trajectory Topology**.

---

## 0. Hero Showcase — L2: 3D Procedural Scene & Crowdsourced Lane-Level HD-Map Closed Loop

<p align="center">
  <img src="docs/media/hero_showcase.gif" width="100%" alt="roadnet-hdmap L2 3D Procedural Scene and Crowdsourced Lane-Level HD-Map Closed Loop">
</p>

<p align="center">
  <a href="docs/media/hero_showcase.mp4"><b>L2 HD Video (MP4)</b></a> ·
  <a href="outputs/scene4_sd3d/sd3d_roam_viewer.html"><b>Offline Interactive 3D WebGL Viewer (zero CDN)</b></a> ·
  <a href="outputs/scene4_sd3d/sd3d_metrics_summary.json"><b>L2 Metrics JSON</b></a>
</p>

### 0.1 L1 Macro Engine: Raw Freight GPS → Intersection Detection & Continuous `Clip` SD-Map

<p align="center">
  <img src="docs/media/l1_sdmap_pipeline_showcase.gif" width="100%" alt="roadnet-hdmap L1 Macro Raw GPS to Continuous SD-Map C++20 Pipeline">
</p>

<p align="center">
  <a href="docs/media/l1_sdmap_pipeline_showcase.mp4"><b>L1 HD Video (MP4)</b></a>
</p>

**Global Base + Local Rules Architecture (`RoadNet v4.2`, C++20):**

1. **Global Fast Kernel (`10 m × 12-dir, K = 12` Valve + 36-bit Streaming Crossing + `2 m` Superpoint DBSCAN)**: Caps multi-day $O(D^2)$ crossing pairs and $O(D^4)$ clustering to an $O(1)$ spatial saturation plateau (`144×` DBSCAN hit reduction), while `100%` turning-point bypass preserves sparse rural branches (`25/25 = 100%` low-frequency retention).
2. **`v4.2` 30s Turning-Chord & Crossing-Angle Purification**: A 3-point local trajectory deflection straightness gate (`≤ 20°`, skipping turn-adjacent chords) paired with a decoupled `60°` crossing-pair angle gate eliminates `287,825` low-frequency turning shortcut chords — cutting crossing candidates by **`-89.8%` (`1.76M → 178.9k`)**, upstream `25–75 m` false approach noise by **`-88.2%` (`4,725 → 559` on `GT #40`)**, and speeding up `Detect` **`4.12×` (`26.30 → 6.39 s`)**.
3. **Mega-Cluster Splitting (Weiszfeld P95 Recursive Halving + Local Rule 1 Corridor Turn-Peak Split & `< 55 m` Subpeak Merge)**: Breaks chained arterial walls into individual intersections (`≥ 300 m` mega-clusters: **`13 → 0`**, max span `2,429 → 298 m`) while lifting 97-AOI intersection recall from **`57.0%` to `93.0%–94.0%`**.
4. **Local Rule 2: Multi-Arm Equal-Weight ($w_a \equiv 1$) Huber Orthogonal Axis Recentering & Continuous `Clip → Fit → Network`**: Excludes `r < 10 m` inner turning arcs and assigns equal topological weight per straight approach arm (`r ∈ [10, 70 m]`), snapping high-imbalance junctions (`main:branch ≥ 5:1`) from **`24.94 m → 8.28 m`** (`global P50: 8.56 m`), gating zero-turn highway overpasses (`0/54` false cuts), and punching out `r = 30 m` junction hubs over continuous regions (`976,792` fragments, `95.7%` inter-junction) to fit an **`844.2 km` (`99.99%` connected)** SD-Map.

---

## 1. Key Benchmark Results

### 1.1 3D Semantic HD-Map Reconstruction Benchmarks (L2-A BEV Contour Map & L2-B Cloud Alignment / Topology)

All L2 Scene-4 evaluations consume **rendered `SE(3)` Z-buffered front-camera RGB/semantic frames** (with lead-vehicle & 3D cone occlusion masking) and **kinematic Ackermann trajectories** (`L = 2.8 m`, `δ ≤ 33°`, `R_min = 4.312 m`) — zero pre-baked Bezier rails.

| Module / Scenario | Baseline | Ours (`roadnet-hdmap`) | Takeaway |
|---|---:|---:|---|
| **L2-A PGO (Urban Canyon Blackout)** | Odom `3.60 m` (1.2 km) / `4.47 m` (J2) | **`0.215 m`** (1.2 km) / **`0.974 m`** (J2) | `-94.0%` / `-78.2%` GNSS-denied drift |
| **L2-A `RETR_CCOMP` Map Compression** | f32 point cloud (`21.6×–90.4×`) | **`18.8 KB/km`** (1.2 km) / **`12.2 KB/km`** (J2) | `22.0 KB/km` (`24.5×`) on real Argoverse-2 |
| **L2-A Semantic ICP + EKF Localization** | Raw odom `50.55 m` / `9.27 m` lat | **`6.4 cm`** (1.2 km) / **`5.4 cm`** (AV2 PIT) | Sub-decimeter lateral lock on decoded contours |
| **L2-A J3 Construction Redraw (`k ≥ 21`)** | `46.2%` obsolete (static) | **`0.0%`** obsolete (`decay=0.45`) | 5-class voting (incl. `GROUND`) clears by pass 11; new line `99.6%` |
| **L2-B CUDA `GeoTransformer` (GTX 1650)** | Raw GPS `0–3.7%` / ICP `10–66.7%` | **`94.4%`** (J1) / **`83.3%`** (S2) / **`50.0%`** (AV2) | `96.9 ms` (`10.3 FPS`, `182.7 MiB`, S2); J1 zero-shot **`2.1 cm / 0.019°`** |
| **L2-B Anti-Noise Topology (`A_mn`)** | Position-only `P = 58.3%` (`F1 = 0.737`) | **`P = 100.0%`** (`F1 = 1.000` S1 / `0.889` J1) | Heading MeanShift + support + time decay (`100%` on AV2) |
| **L2-B Emergent Bulb U-Turn (`Medoid`)** | Rule spline `1.86 m` (J1) / `6.23 m` (S1) | **`0.055 m`** (J1) / **`0.44 m`** (S1) | **`34×` / `14×` lower ADE** vs rigid semicircle |
| **Sweep A (`Pitch 0→1.2° × Wear 0→50%`)** | `0%` wear `0.611 → 0.386` IoU | `50%` wear `0.373 → 0.319` IoU | EKF lat err stays `0.043–0.159 m` under jitter |
| **Sweep B (`GPS Drift ±0.8→±4.5 m / ±28°`)** | ICP `93.2% → 25.0%` RR | **`88.6% → 84.1%`** RR (`CUDA GeoTrans`) | Near-flat recall across extreme non-RTK drift |
| **Sweep C (`Illegal 0→20% + Redraw`)** | Position-only `P: 100 → 50.0%` (`F1: 66.7%`) | **`P: 100 → 66.7%`** (`F1: 80.0%`) | `+13.3–20.0 pt` active-phase F1 across violations |

### 1.2 Raw GPS Macro SD-Map Reconstruction & C++ Operator Benchmarks (L1: `RoadNet v2 → v4.2`)

| Generation / Operator | Runtime & Memory | Candidate / Span Control | 97-AOI `F1` / `P` / `R` | Accuracy (`P50` / Subgroups) |
|---|---|---|---:|---|
| **`v2` Baseline** | `Detect >285.5 s` / `Clip >300 s` | `≥300 m` mega-clusters: `13` (max `2,429 m`) | `0.683` (`R = 57.0%`) | `P50 = 19.5 m` |
| **`v3-4` Split Era** | `~300 km × 7 d` model: `59.7 h` | Recursive halving + Rule 1 | `0.821` (`R = 78.0%`) | `P50 = 18.7 m` (`R8: 18.5 m`) |
| **`v4.1` Saturated Core** | `Detect 26.30 s` · cont. `62.13 s` (`1,085 MiB`) | `1.76M` cross cands · `K = 12` plateau | `0.900` (`R = 94.0%`) | `P50 = 12.37 m` (`P90 = 34.48 m`) |
| **`v4.2` Purified (Default)** | **`Detect 6.39 s` (`4.12×`)** · cont. **`42.35 s` (`655.5 MiB`, `-39.6%`)** · `Clip 9.98 s` | **`178.9k` (`-89.8%`)** · `≥300 m`: **`0`** · `288k` chords skipped · **`844.2 km` (`99.99%` connected)** | **`0.930`** (`P=93.0% / R=93.0%`) | **`P50 = 8.56 m`** · `≥5:1 (n=26):` **`24.9 → 8.28 m`** · `≥5k pts (n=14):` **`30.5 → 8.08 m`** |

- **300 km × 7 d Scaling Model**: `v3` $O(D^2)/O(D^4)$ `59.7 h` → `v4/v4.2` saturated platform **`10.4 min` (`344×`)**, validated against real 3-day core (`21.5×` modeled vs `19.6×` measured, **`91.2%`** agreement).
- **Hard Boundary & Ingestion Checks**: Rural low-frequency `K = 12` turn bypass **`25/25 = 100.0%`** retained; G5 highway overpass `conn == 1` gate **`0/54 (0.00%)`** false cuts into `Clip/Network`; PostGIS streaming cursor **`-41.6%`** memory; skewed `66.3°` junction (`IID 816`) preserved (`conn == 1`). On ultra-sparse 1-day freight data, `v4.2 (ms=6)` improves `P50` (`16.73 → 8.54 m`, `-49.0%`) with recall trade-off (`F1 = 0.820`, `ms=4 → 0.843`).

---

## 2. Visual Benchmarks

### 2.1 L2: 3D Procedural Sensor & Multi-Trip Intersection Topology

<p align="center">
  <img src="docs/figures/fig_p2_1_sd_to_3d_procedural_roam.png" width="100%" alt="Real L1 SD Seed to Procedural 3D Scene and Consistent Front-Camera Sensor">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_3_geotrans_ackermann_topology.png" width="100%" alt="L2-B Cloud SE(2) Submap Registration, Heading MeanShift Topology and Emergent Ackermann Bulb U-Turn">
</p>

### 2.2 L1: C++ Operator Performance, Recall Progression & Rule Purification

<p align="center">
  <img src="docs/figures/fig_l1_1_cpp_perf_and_recall_progression.png" width="100%" alt="L1 C++20 Operator Complexity Scaling, Wall-Clock Speedup, Recall Progression and Continuous 844.2 km SD-Map">
</p>
<p align="center">
  <img src="docs/figures/fig_l1_2_global_local_rules_and_purification.png" width="100%" alt="L1 v4.2 30s Turning-Chord Purification, Equal-Arm Rule-2 Huber Recentering, Error CDF and Subgroup Bars">
</p>

---

## 3. Quick Start

```bash
# 1. Clone & install into an isolated environment (Python 3.11 recommended)
git clone https://github.com/DistantHill/roadnet-hdmap.git && cd roadnet-hdmap
bash scripts/create_dedicated_venv.sh   # or: uv venv && uv pip install -r requirements.txt && uv pip install -e . --no-deps

# 2. Verify all unit & integration tests (31 passed on CUDA env; 25 passed / 6 skipped CPU-only)
.venv/bin/python -m pytest tests -q

# 3. Run standalone L2 demos (CPU-ready; Demo 2 & Demo 4 automatically accelerate on CUDA)
.venv/bin/python demos/demo1_intersection_topology.py        # L2-B: Intersection polygon, 3m MeanShift, A_mn & Medoid U-turn
.venv/bin/python demos/demo2_cloud_alignment.py              # L2-B: CUDA Semantic GeoTransformer submap registration
.venv/bin/python demos/demo3_roadmap_ipm_compression.py      # L2-A: 12x8m IPM, canyon PGO & RETR_CCOMP compression
.venv/bin/python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

Open [`outputs/scene4_sd3d/sd3d_roam_viewer.html`](outputs/scene4_sd3d/sd3d_roam_viewer.html) directly in any browser (zero external CDNs) to orbit J1/J2/J3 in 3D, toggle construction cones & yellow diversion markings, or replay first-person Ackermann ego drives. Optional CUDA checkpoints (`*.pt`) are excluded from git (`--ckpt <path>` to load custom weights; `268.5 MiB` peak inference VRAM).

```text
src/crowdsourced_map/
├── on_vehicle/          # L2-A: 12x8m IPM, 0.1m 5-class voxel voting, RETR_CCOMP, PGO, Semantic ICP+EKF
├── cloud_alignment/     # L2-B: Semantic GeoTransformer (CUDA), FPFH+RANSAC, Open3D ICP
├── topology/            # L2-B: Intersection Polygon, Heading MeanShift, A_mn, Medoid
├── sd3d_benchmark/      # L1 SD seeds -> Procedural 3D lofting, Ackermann traffic, SE(3) Z-buf camera, GLB/WebGL
├── datasets/            # Synthetic scenes & Argoverse-2 / OpenLane-V2 / SinD loader adapters
└── evaluation/          # 5m ADE/MDE, topology Precision/Recall/F1, KB/km
demos/                   # demo1..demo4 runnable end-to-end entrypoints
docs/media/              # L2 hero_showcase.{gif,mp4} & L1 l1_sdmap_pipeline_showcase.{gif,mp4}
docs/figures/            # L2 (fig_p2_1..4) & L1 (fig_l1_1..2) benchmark figures
outputs/scene4_sd3d/     # Pre-exported J1/J2/J3 .glb meshes, offline WebGL viewer & metrics JSON
```

**Future Extension:** Photorealistic UE4 evaluation via pre-baked CARLA `Town05 / Town10HD` semantic assets + OpenDRIVE ground truth (avoiding unbaked OpenDRIVE Standalone semantic tags).

---

## Acknowledgments

The L2 semantic mapping, cloud `SE(2)` registration, and geometry-driven intersection topology design draws architectural inspiration from prior research on lightweight crowdsourced semantic mapping and traffic-flow topology generation by Qin et al. (*RoadMap*, ICRA 2021, `arXiv:2106.02527`; *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario*, IEEE RA-L 2023) as well as geometric transformer point-cloud registration (*GeoTransformer*, CVPR 2022).
