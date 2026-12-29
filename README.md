# roadnet-hdmap

[![C++20 L1 Engine](https://img.shields.io/badge/L1%20Engine-C%2B%2B20%20%7C%20Zero%20Deps-1D5B9B.svg)](#41-build--test-c20-l1-geometric-engine-zero-external-deps)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1D5B9B.svg)](#42-run-python-l2--sd3d-benchmark-cpu-mode-vs-cuda-mode)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Optional-1F7A5C.svg)](#42-run-python-l2--sd3d-benchmark-cpu-mode-vs-cuda-mode)
[![Tests](https://img.shields.io/badge/Tests-CTest%205%2F5%20%7C%20Pytest%2031%20passed-1F7A5C.svg)](#4-quick-start-reproducible-from-clean-clone)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-64748B.svg)](LICENSE)

> **End-to-End Architecture:** **`cpp/`** implements a standalone, zero-database C++20 **`L1` Macro SD Road-Network Engine** (`Refine → Detect v4.2 → Clip → Fit → Network`, `844.2 km`, `F1 = 0.930`) with built-in CSV/GeoJSON I/O and `5/5` CTest checks. Exported urban junction seeds (`fuping_l1_sd_seeds.json`) feed directly into **`src/crowdsourced_map/`**, which generates a **procedural `SD→3D` roamable benchmark** (`.glb` meshes + zero-CDN WebGL viewer + `SE(3)` front-camera renderer). Rendered camera frames and Ackermann trajectories close the loop through **`L2-A` (`18.8 KB/km` BEV contour mapping & EKF localization)** and **`L2-B` (CUDA `SE(2)` submap registration & trajectory topology)**.

---

## 1. End-to-End Visual Showcases

### 1.1 L1 C++20 Macro SD Road-Network Engine

<p align="center">
  <img src="docs/media/l1_sdmap_pipeline_showcase.gif" width="100%" alt="L1 C++20 Macro SD Road-Network Pipeline: Raw Freight GPS to Continuous 844.2 km SD-Map">
</p>

<p align="center">
  <a href="docs/media/l1_sdmap_pipeline_showcase.mp4"><b>L1 HD Video (MP4)</b></a>
</p>

**Global Base + Local Rules Architecture (`RoadNet v4.2`, C++20 — [`cpp/`](cpp/)):**

1. **Directional Saturation & Streaming Spatial Index (`10 m × 12-dir, K = 12` + 36-bit AABB Mask + `2 m` Superpoint DBSCAN):** Bounds multi-day $O(D^2)$ crossing pairs and $O(D^4)$ clustering to an $O(1)$ spatial saturation plateau (`144×` DBSCAN hit reduction), while `100%` turning-point bypass preserves sparse rural branches (`25/25 = 100%` low-frequency retention).
2. **`v4.2` 30s Turning-Chord & Crossing-Angle Purification:** A 3-point local trajectory deflection straightness gate (`≤ 20°`, skipping turn-adjacent chords) paired with a decoupled `60°` crossing-pair angle gate eliminates `287,825` low-frequency turning shortcut chords — cutting crossing candidates by **`-89.8%` (`1.76M → 178.9k`)**, upstream `25–75 m` false approach noise by **`-88.2%` (`4,725 → 559` on a `9.8:1` imbalanced arterial junction)**, and speeding up `Detect` **`4.12×` (`26.30 → 6.39 s`)**.
3. **Mega-Cluster Splitting & Equal-Arm Huber Recentering (`Rule 1` + `Rule 2`):** Recursive Weiszfeld P95 halving, corridor turn-peak splitting, and `< 55 m` sub-peak merging eliminate chained arterial walls (`≥ 300 m` clusters: **`13 → 0`**, max span `2,429 → 298 m`) while raising 100-junction frozen urban benchmark recall from **`57.0%` to `93.0%–94.0%`**. Excluding `r < 10 m` inner turning arcs and applying equal topological weight per straight approach arm ($w_a \equiv 1$, `r ∈ [10, 70 m]`) snaps high-imbalance junctions (`main:branch ≥ 5:1`) from **`24.94 m → 8.28 m`** (`global P50: 8.56 m`).
4. **Grade-Separated Gating & Continuous `Clip → Fit → Network`:** Strict `connectivity_status == 1` gating blocks zero-turn highway overpasses (`0/54` false cuts). Punching out `r = 30 m` junction hubs over continuous urban regions (`976,792` fragments, `95.7%` inter-junction) feeds an exact $O(N)$ pentadiagonal `LDL^T` smoother to assemble an **`844.2 km` (`99.99%` connected)** SD-Map.

### 1.2 Procedural SD-to-3D Benchmark & L2 Closed-Loop Mapping

<p align="center">
  <img src="docs/media/hero_showcase.gif" width="100%" alt="Procedural SD-to-3D Benchmark and L2 Closed-Loop Semantic Mapping">
</p>

<p align="center">
  <a href="docs/media/hero_showcase.mp4"><b>L2 HD Video (MP4)</b></a> ·
  <a href="outputs/scene4_sd3d/sd3d_metrics_summary.json"><b>L2 Metrics JSON</b></a> ·
  <code>outputs/scene4_sd3d/sd3d_roam_viewer.html</code> <i>(zero-CDN standalone file — clone and open locally in any browser)</i>
</p>

> **Interactive 3D Viewer Note:** GitHub renders `.html` links as raw source code. To orbit `J1 / J2 / J3`, toggle construction cones and yellow diversion markings, or replay first-person Ackermann drives interactively, clone the repo and open [`outputs/scene4_sd3d/sd3d_roam_viewer.html`](outputs/scene4_sd3d/sd3d_roam_viewer.html) directly in your browser (zero external CDNs required).

---

## 2. Quantitative Benchmarks

### 2.1 L1 Macro SD-Map Reconstruction & C++20 Operator Benchmarks (`v2 → v4.2`)

Evaluated on the **100-junction frozen urban benchmark** (97 valid observable junctions), a `300 km × 7 d` analytical scaling model calibrated against a real 3-day urban core, and non-urban boundary slices:

| Generation / Operator | Runtime & Peak Memory | Candidate / Span Control | Urban Benchmark `F1` (`P / R`) | Center Accuracy (`P50` / Subgroups) |
|---|---|---|---:|---|
| **`v2` Baseline** | `Detect >285.5 s` · `Clip >300 s` | `≥300 m` mega-clusters: `13` (max `2,429 m`) | `0.683` (`R = 57.0%`) | `P50 = 19.5 m` |
| **`v3-4` Split Era** | `300 km × 7 d` model: `59.7 h` | Recursive halving + Rule 1 | `0.821` (`R = 78.0%`) | `P50 = 18.7 m` (unregularized centroid baseline: `18.5 m`) |
| **`v4.1` Saturated Core** | `Detect 26.30 s` · cont. `62.13 s` (`1,085 MiB`) | `1.76M` cross cands · `K = 12` plateau | `0.900` (`R = 94.0%`) | `P50 = 12.37 m` (`P90 = 34.48 m`) |
| **`v4.2` Purified (Default)** | **`Detect 6.39 s` (`4.12×`)** · cont. **`42.35 s` (`655.5 MiB`, `-39.6%`)** · `Clip 9.98 s` | **`178.9k` (`-89.8%`)** · `≥300 m`: **`0`** · `288k` chords skipped · **`844.2 km` (`99.99%` connected)** | **`0.930`** (`P=93.0% / R=93.0%`) | **`P50 = 8.56 m`** · `≥5:1 imbalance (n=26):` **`24.9 → 8.28 m`** · `≥5k pts (n=14):` **`30.5 → 8.08 m`** |

- **300 km × 7 d Scaling Model:** `v3` $O(D^2)/O(D^4)$ `59.7 h` → `v4/v4.2` saturated platform **`10.4 min` (`344×`)**, validated against the real 3-day urban core (`21.5×` modeled vs `19.6×` measured, **`91.2%`** agreement).
- **Hard Boundary & Database Ingestion Checks:** Rural low-frequency `K = 12` turn bypass **`25/25 = 100.0%`** retained; G5 highway overpass `conn == 1` gate **`0/54 (0.00%)`** false cuts into `Clip/Network`; PostGIS streaming cursor **`-41.6%` hotspot grid query latency (`2.56 s → 1.49 s`)**; skewed `66.3°` junction preserved (`conn == 1`). On ultra-sparse 1-day freight data, `v4.2 (min_samples=6)` halves `P50` error (`16.73 → 8.54 m`, `-49.0%`) with a slight recall trade-off (`F1 = 0.820`; `min_samples=4 → 0.843`).

### 2.2 SD-to-3D Procedural & L2 Lane-Level Mapping Benchmarks (`L2-A` & `L2-B`)

**Evaluated Procedural Scenarios (exported from real L1 urban seeds, `EPSG:32649`):**
- **`J1` (`6:2` median-island U-turn):** Asymmetric 6-lane arterial × 2-lane branch crossroad with raised central median island and bulb-shape U-turn flow.
- **`J2` (`66.3°` oblique `214 m` urban canyon):** Skewed arterial junction embedded in a GNSS-denied high-rise corridor (`213.84 m`, `76` blackout frames).
- **`J3` (`20`-pass cone & yellow-diversion work zone):** Multi-pass lane-redraw intersection introducing 3D construction cones and yellow diversion markings starting at pass `7` (`k ≥ 21` trips).

All `SD→3D` evaluations consume **rendered `SE(3)` Z-buffered front-camera RGB/semantic frames** (with lead-vehicle & 3D cone occlusion masking) and **kinematic Ackermann trajectories** (`L = 2.8 m`, `δ ≤ 33°`, `R_min = 4.312 m`) — zero pre-baked Bezier rails. Additional multi-trip benchmarks evaluate a **108-trip topology benchmark** (complex 4-way intersection with `5%` illegal lane-changes) and a **24-pair registration benchmark** (low-overlap `25×25 m` local vs `50×50 m` global submaps).

| Module / Scenario | Baseline | Ours (`roadnet-hdmap`) | Takeaway |
|---|---:|---:|---|
| **L2-A PGO (Urban Canyon Blackout)** | Odom `3.60 m` (1.2 km) / `4.47 m` (J2) | **`0.215 m`** (1.2 km) / **`0.974 m`** (J2) | `-94.0%` / `-78.2%` GNSS-denied drift |
| **L2-A `RETR_CCOMP` Map Compression** | f32 point cloud (`21.6×–90.4×`) | **`18.8 KB/km`** (1.2 km) / **`12.2 KB/km`** (J2) | `22.0 KB/km` (`24.5×`) on real Argoverse-2 |
| **L2-A Semantic ICP + EKF Localization** | Raw odom `50.55 m` / `9.27 m` lat | **`6.4 cm`** (1.2 km) / **`5.4 cm`** (AV2 PIT) | Sub-decimeter lateral lock on decoded contours |
| **L2-A J3 Construction Redraw (`k ≥ 21`)** | `46.2%` obsolete (static) | **`0.0%`** obsolete (`decay=0.45`) | 5-class voting (incl. `GROUND`) clears by pass 11; new line `99.6%` |
| **L2-B CUDA `SemanticGeoTransformer`** | Raw GPS `0–3.7%` / ICP `10–66.7%` | **`94.4%`** (J1) / **`83.3%`** (24-pair) / **`50.0%`** (AV2) | `96.9 ms` (`10.3 FPS`, `182.7 MiB` on GTX 1650); J1 zero-shot **`2.1 cm / 0.019°`** |
| **L2-B Anti-Noise Topology (`A_mn`)** | Position-only `P = 58.3%` (`F1 = 0.737`) | **`P = 100.0%`** (`F1 = 1.000` 108-trip / `0.889` J1) | Heading MeanShift + support + time decay (`100%` on AV2) |
| **L2-B Emergent Bulb U-Turn (`Medoid`)** | Rule spline `1.86 m` (J1) / `6.23 m` (108-trip) | **`0.055 m`** (J1) / **`0.44 m`** (108-trip) | **`34×` / `14×` lower ADE** vs rigid semicircle |
| **Sweep A (`Pitch 0→1.2° × Wear 0→50%`)** | `0%` wear `0.611 → 0.386` IoU | `50%` wear `0.373 → 0.319` IoU | EKF lat err stays `0.043–0.159 m` under jitter |
| **Sweep B (`GPS Drift ±0.8→±4.5 m / ±28°`)** | ICP `93.2% → 25.0%` RR | **`88.6% → 84.1%`** RR (`CUDA GeoTrans`) | Near-flat recall across extreme non-RTK drift |
| **Sweep C (`Illegal 0→20% + Redraw`)** | Position-only `P: 100 → 50.0%` (`F1: 66.7%`) | **`P: 100 → 66.7%`** (`F1: 80.0%`) | `+13.3–20.0 pt` active-phase F1 across violations |

---

## 3. Architecture & Diagnostic Gallery

### 3.1 L1: C++20 Operator Performance, Recall Progression & Rule Purification

<p align="center">
  <img src="docs/figures/fig_l1_1_cpp_perf_and_recall_progression.png" width="100%" alt="L1 C++20 Operator Complexity Scaling, Wall-Clock Speedup, Recall Progression and Continuous 844.2 km SD-Map">
</p>
<p align="center">
  <img src="docs/figures/fig_l1_2_global_local_rules_and_purification.png" width="100%" alt="L1 v4.2 30s Turning-Chord Purification, Equal-Arm Rule-2 Huber Recentering, Error CDF and Subgroup Bars">
</p>

### 3.2 SD→3D & L2: Procedural Sensor & Multi-Trip Intersection Topology

<p align="center">
  <img src="docs/figures/fig_p2_1_sd_to_3d_procedural_roam.png" width="100%" alt="Real L1 SD Seed to Procedural 3D Scene and Consistent Front-Camera Sensor">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_3_geotrans_ackermann_topology.png" width="100%" alt="L2-B Cloud SE(2) Submap Registration, Heading MeanShift Topology and Emergent Ackermann Bulb U-Turn">
</p>

<details>
<summary><b>More Diagnostics — L2-A 3D-Camera Closed Loop & Controlled Degradation Knob Sweeps (click to expand)</b></summary>
<p align="center">
  <img src="docs/figures/fig_p2_2_roadmap_3d_cam_closed_loop.png" width="100%" alt="L2-A 3D-Camera Closed Loop: J2 Oblique Canyon PGO, RETR_CCOMP Compression and J3 Construction Redraw Forgetting">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_4_custom_benchmark_knob_sweeps.png" width="100%" alt="Controlled Degradation Knob Sweeps A (Pitch x Wear), B (GPS Drift) and C (Illegal Ratio + Construction Redraw)">
</p>
</details>

---

## 4. Quick Start (Reproducible from Clean Clone)

```bash
git clone https://github.com/DistantHill/roadnet-hdmap.git && cd roadnet-hdmap
```

### 4.1 Build & Test C++20 L1 Geometric Engine (Zero External Deps)

Requires only a C++20 compiler (e.g., GCC 11+ / Clang 14+) and CMake 3.20+. OpenMP is auto-detected with a standard C++20 `std::thread` fallback (`-DROADNET_WITH_OPENMP=OFF`), and Parquet is disabled by default (`-DROADNET_WITH_PARQUET=OFF`) in favor of built-in RFC-4180 CSV + GeoJSON + JSON metrics I/O.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure

# Run the built-in 5-stage synthetic corridor demo (~11 ms) and export GeoJSONs
./cpp/build/roadnet_l1_cli --generate-demo-corridor --output-dir demo_out
```

Supported CLI flags: `--input-csv <path>`, `--output-dir <path>`, `--preset <v42|v41>`, `--generate-demo-corridor`, `--threads <N>`, `-h/--help`.

### 4.2 Run Python L2 & SD→3D Benchmark (CPU Mode vs CUDA Mode)

```bash
# 1. Create an isolated Python 3.11 environment and install CPU dependencies
bash scripts/create_dedicated_venv.sh   # Windows: pwsh -File scripts/create_dedicated_venv.ps1
#    or manually: uv venv --python 3.11 .venv && uv pip install -r requirements.txt && uv pip install -e . --no-deps

# 2. (Optional) Enable CUDA acceleration for L2-B SemanticGeoTransformer & GPU-batched ICP
#    Install PyTorch matching your CUDA toolkit (https://pytorch.org/get-started/locally/):
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu121

# 3. Run unit & integration tests
#    - With PyTorch CUDA + optional datasets:  31 passed
#    - CPU-only clean clone (no torch / no AV2): 25 passed, 6 skipped (automatically skips GPU/external-data tests)
.venv/bin/python -m pytest tests -q

# 4. Run standalone L2 & SD→3D demos (if no *.pt checkpoint is passed, Demo 2 trains briefly from scratch in ~30 s)
.venv/bin/python demos/demo1_intersection_topology.py        # L2-B: Intersection polygon, 3m MeanShift, A_mn & Medoid U-turn
.venv/bin/python demos/demo2_cloud_alignment.py              # L2-B: SemanticGeoTransformer SE(2) submap registration
.venv/bin/python demos/demo3_roadmap_ipm_compression.py      # L2-A: 12x8m IPM, canyon PGO & RETR_CCOMP compression
.venv/bin/python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

Optional external real-world dataset tests (Argoverse-2 / Kashiwanoha Lanelet2) are auto-skipped when absent; set `ROADNET_SCALE_DATA_ROOT` to point to a local dataset bundle. Optional pre-trained PyTorch checkpoints (`*.pt`) are excluded from git (`--ckpt <path>` to load custom weights; `268.5 MiB` peak inference VRAM on GTX 1650).

---

## 5. Repository Structure

```text
roadnet-hdmap/
├── cpp/                         # L1 standalone C++20 Macro SD Engine (zero external deps, 5/5 CTest)
│   ├── CMakeLists.txt           # CMake 3.20+ target-based build (roadnet_l1, roadnet_l1_cli, test_roadnet_l1)
│   ├── include/roadnet/l1/      # types, config (v42/v41), spatial_index, stages, pipeline, io
│   ├── src/                     # spatial_index, refine, detect, clip, fit (O(N) LDL^T), network, io, pipeline
│   ├── apps/roadnet_l1_cli.cpp  # Standalone CLI (--generate-demo-corridor, --input-csv, --preset v42|v41)
│   └── tests/test_roadnet_l1.cpp# 5 CTest suites: K=12 saturation, v4.2 gate, Rule 1/2, overpass, E2E GeoJSON
├── src/crowdsourced_map/
│   ├── on_vehicle/              # L2-A: 12x8m IPM, 0.1m 5-class voxel voting, RETR_CCOMP, PGO, Semantic ICP+EKF
│   ├── cloud_alignment/         # L2-B: SemanticGeoTransformer (CUDA/CPU), FPFH+RANSAC, Open3D ICP
│   ├── topology/                # L2-B: Intersection Polygon, Heading MeanShift, A_mn, Medoid
│   ├── sd3d_benchmark/          # L1 SD seeds -> Procedural 3D lofting, Ackermann traffic, SE(3) Z-buf, GLB/WebGL
│   ├── datasets/                # Synthetic scenes & Argoverse-2 / Kashiwanoha / SinD CSV loader adapters
│   └── evaluation/              # 5m ADE/MDE, topology Precision/Recall/F1, KB/km
├── configs/                     # Default YAML parameters for L2-A & L2-B subsystems
├── demos/                       # demo1..demo4 & multi-city fleet scaling entrypoints
├── tests/                       # 31 pytest unit & integration tests (auto-skip GPU/external data when absent)
├── scripts/                     # Dedicated venv setup (.sh/.ps1) & showcase renderer
├── docs/media/                  # L1 & L2 animated showcase GIFs (<2.5 MiB combined) and HD MP4s
├── docs/figures/                # L1 (fig_l1_1..2) & L2 (fig_p2_1..4) benchmark figures
└── outputs/scene4_sd3d/         # Pre-exported J1/J2/J3 .glb meshes, offline WebGL viewer & metrics JSON
```

**Future Extension:** Photorealistic UE4 evaluation via pre-baked CARLA `Town05 / Town10HD` semantic assets + OpenDRIVE ground truth.

---

## Acknowledgments

The L2 semantic mapping, cloud `SE(2)` registration, and geometry-driven intersection topology design draws architectural inspiration from prior research on lightweight crowdsourced semantic mapping and traffic-flow topology generation by Qin et al. (*RoadMap*, ICRA 2021, `arXiv:2106.02527`; *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario*, IEEE RA-L 2023) as well as geometric transformer point-cloud registration (*GeoTransformer*, CVPR 2022).

## License

Released under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`, source-available; not OSI-approved open source).
