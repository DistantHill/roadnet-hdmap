<div align="center">
  <h1>RoadNet-HDMap</h1>
  <p>From city-scale GPS trajectories to procedural 3D scenes and lane-level semantic maps</p>
  <p>
    <a href="#c20-macro-engine"><img src="https://img.shields.io/badge/Engine-C%2B%2B20%20Zero%20Deps-1D5B9B.svg" alt="C++20 Zero Deps"></a>
    <a href="#python-lane-level-mapping--3d-benchmark"><img src="https://img.shields.io/badge/Python-3.11%2B-1D5B9B.svg" alt="Python 3.11+"></a>
    <a href="#python-lane-level-mapping--3d-benchmark"><img src="https://img.shields.io/badge/PyTorch-CUDA%20Optional-1F7A5C.svg" alt="PyTorch CUDA Optional"></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-CTest%205%20%7C%20Pytest%2031-1F7A5C.svg" alt="Tests"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-64748B.svg" alt="License MITNC-1.1"></a>
  </p>
</div>

<p align="center">
  <img src="docs/media/hero_showcase.gif" width="100%" alt="RoadNet-HDMap procedural 3D road benchmark and closed-loop lane-level semantic mapping">
</p>

<p align="center">
  <a href="docs/media/hero_showcase.mp4"><b>HD Video</b></a> ·
  <a href="docs/media/l1_sdmap_pipeline_showcase.mp4"><b>Macro Pipeline Video</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

## Overview

RoadNet-HDMap reconstructs continuous standard-definition road graphs directly from noisy vehicle GPS traces and closes the loop down to lane-level semantic maps. Exported urban junction seeds drive a kinematic 3D road simulator whose rendered front-camera frames validate localization, submap registration, and multi-trip topology extraction.

- **Macro Road-Network Engine** — Standalone zero-dependency C++20 pipeline in [`cpp/`](cpp/) turning raw freight GPS into connected GeoJSON road graphs with built-in CSV and JSON I/O.
- **Procedural SD-to-3D Simulator** — Real urban junction seeds lofted into glTF meshes, Z-buffered pinhole camera frames, Ackermann vehicle motion, and a standalone WebGL viewer.
- **Crowdsourced Lane-Level Mapping** — Compact BEV contour compression, GNSS-denied pose-graph optimization, semantic EKF localization, neural submap registration, and multi-trip intersection topology recovery.

## System Pipeline

```mermaid
flowchart LR
    A[Raw GPS Traces] --> B[Macro Road-Network Engine]
    B --> C[Urban Junction Seeds]
    C --> D[Procedural 3D Simulator]
    D --> E[Rendered Camera Frames]
    E --> F[BEV Mapping and EKF]
    E --> G[Submap Registration]
    E --> H[Intersection Topology]
```

<p align="center">
  <img src="docs/media/l1_sdmap_pipeline_showcase.gif" width="100%" alt="RoadNet macro road-network pipeline from raw GPS trajectories to an 844.2 km connected road graph">
</p>

The macro engine runs in four stages:

1. **Directional Saturation & Streaming Spatial Index** — A 10 m by 12-direction grid capped at 12 tracks per bin, paired with a 36-bit AABB mask and 2 m superpoint DBSCAN, bounds crossing-pair and clustering cost to a constant plateau in dense corridors, while turning-point bypass retains sparse rural branches.
2. **Turning-Chord & Crossing-Angle Purification** — A 3-point local deflection gate under 20 deg combined with a decoupled 60 deg crossing-pair gate removes 287,825 shortcut chords, cutting crossing candidates by 89.8% and speeding up junction detection by 4.12x.
3. **Mega-Cluster Splitting & Equal-Arm Huber Recentering** — Recursive Weiszfeld halving and corridor turn-peak splitting eliminate every cluster longer than 300 m, while equal topological weighting per straight approach arm removes main-to-branch center drift.
4. **Grade-Separated Gating & Continuous Reconstruction** — Strict turn-connectivity gating prevents false cuts on highway overpasses, and punching out 30 m junction hubs feeds an `O(N)` pentadiagonal `LDL^T` smoother to assemble an 844.2 km road graph at 99.99% connectivity.

## Benchmarks

Procedural scenarios are seeded directly from extracted urban junctions in `EPSG:32649` and consume rendered front-camera frames with occlusion masking plus kinematic Ackermann trajectories.

- **J1** — Asymmetric crossroad of a 6-lane arterial and a 2-lane branch with a raised median island and bulb U-turn flow.
- **J2** — Skewed 66.3 deg arterial junction embedded in a 213.8 m urban canyon containing 76 GNSS-blackout frames.
- **J3** — 20-pass lane-redraw work zone introducing 3D construction cones and yellow diversion markings starting at pass 7.

GitHub displays `.html` files as source. Clone the repository and open [`sd3d_roam_viewer.html`](outputs/scene4_sd3d/sd3d_roam_viewer.html) locally to orbit J1–J3, toggle work-zone assets, and replay Ackermann drives with no external CDN.

### Macro Road-Network Extraction

| Method | F1 ↑ | Recall % ↑ | Center P50 m ↓ |
| :--- | :---: | :---: | :---: |
| Baseline clustering | 0.683 | 57.0 | 19.5 |
| + Mega-cluster split | 0.821 | 78.0 | 18.7 |
| + Directional saturation | 0.900 | **94.0** | 12.37 |
| RoadNet | **0.930** | 93.0 | **8.56** |

<sub>Evaluated on 97 observable junctions from the 100-junction frozen urban benchmark. Baseline clustering exceeds 285.5 s in Detect and 300 s in Clip with 13 mega-clusters spanning up to 2,429 m. RoadNet achieves 93.0% precision, zero mega-clusters above 300 m, and 9.98 s Clip time.</sub>

| Variant | Detect s ↓ | Continuous s ↓ | Peak RAM MiB ↓ | Crossing Pairs k ↓ | Center P50 m ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Without purification | 26.30 | 62.13 | 1,085 | 1,760 | 12.37 |
| RoadNet | **6.39** | **42.35** | **655.5** | **178.9** | **8.56** |

<sub>C++20 operator comparison on the same urban core. Equal-arm Huber recentering lowers P50 center error from 24.94 to 8.28 m on junctions with at least 5:1 flow imbalance and from 30.5 to 8.08 m on dense junctions with at least 5,000 points.</sub>

**Scaling and boundary checks:**

- **Scaling model** — On a 300 km by 7-day analytical workload, directional saturation reduces runtime from 59.7 h to 10.4 min with 91.2% agreement against a 3-day urban core.
- **Rural and overpass slices** — Turning-point bypass retains 25 of 25 low-frequency rural turns, and turn-connectivity gating triggers zero false cuts across 54 highway overpasses.
- **Database ingestion** — Streaming PostGIS hotspot grid queries drop latency by 41.6%, from 2.56 to 1.49 s.
- **Sparse 1-day freight** — Tighter minimum-sample clustering halves P50 center error from 16.73 to 8.54 m at F1 0.820.

### On-Vehicle BEV Mapping & Localization

| Scenario | Length m | Odom RMSE m ↓ | PGO RMSE m ↓ | Drift Reduction % ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Synthetic corridor | 1,200 | 3.60 | **0.215** | 94.0 |
| J2 oblique canyon | 213.8 | 4.47 | **0.974** | 78.2 |

<sub>Blackout-window pose-graph optimization RMSE inside GNSS-denied segments.</sub>

| Scenario | Length m | Footprint KB/km ↓ | Ratio vs F32 ↑ | Odom Lat Mean m ↓ | EKF Lat Mean m ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Synthetic corridor | 1,200 | 18.8 | 21.6 | 50.55 | **0.064** |
| J2 oblique canyon | 213.8 | 12.2 | 90.4 | 9.27 | **0.636** |
| Argoverse-2 PIT | 145.3 | 22.0 | 24.5 | 0.82 | **0.054** |

<sub>Contour-compressed BEV vector map footprint versus float32 point clouds and mean lateral localization error against decoded contours using semantic ICP plus EKF.</sub>

| Fusion Policy | Obsolete Marking % ↓ | New Diversion % ↑ | EKF Lat Mean m ↓ |
| :--- | :---: | :---: | :---: |
| Static accumulation | 46.2 | 99.6 | **0.016** |
| Decay voting | **0.0** | 99.6 | 0.027 |

<sub>Multi-pass lane redraw on J3 across 20 passes with construction cones and yellow diversion markings introduced at pass 7. Five-class voting including ground with decay 0.45 clears obsolete markings by pass 11.</sub>

### Cloud Submap Registration

| Method | J1 Recall % ↑ | 24-Pair Recall % ↑ | Argoverse-2 PIT Recall % ↑ |
| :--- | :---: | :---: | :---: |
| Raw GPS | 3.7 | 0.0 | 0.0 |
| Semantic ICP | 66.7 | 12.5 | 10.0 |
| SemanticGeoTransformer | **94.4** | **83.3** | **50.0** |

<sub>Registration recall evaluates `SE(2)` alignment at thresholds of 1.0 m and 10 deg across 54 rendered J1 packets, 0.3 m and 2 deg across 24 low-overlap synthetic pairs, and 0.5 m and 3 deg across 10 Argoverse-2 PIT pairs. Zero-shot SemanticGeoTransformer attains 2.1 cm median translation error and 0.019 deg median rotation error on J1. On GTX 1650, 24-pair inference averages 96.9 ms at 10.3 FPS and 182.7 MiB peak VRAM; J1 inference uses 268.5 MiB peak VRAM. FPFH plus RANSAC achieves 4.2% recall on the 24-pair benchmark and 30.0% on Argoverse-2 PIT.</sub>

### Multi-Trip Intersection Topology & U-Turn Geometry

| Method | 108-Trip Precision % ↑ | 108-Trip F1 ↑ | J1 Precision % ↑ | J1 F1 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Position-only baseline | 58.3 | 0.737 | 62.5 | 0.769 |
| Heading MeanShift + decay | **100.0** | **1.000** | **100.0** | **0.889** |

<sub>Intersection connectivity recovery on the 108-trip four-way benchmark with 5% illegal lane changes and on 80 Ackermann trips in J1 aligned by SemanticGeoTransformer. On Argoverse-2 PIT real tracks, the filtered graph achieves 100.0% precision, 60.0% recall, and 0.750 F1.</sub>

| Method | J1 ADE m ↓ | J1 MDE m ↓ | 108-Trip ADE m ↓ | 108-Trip MDE m ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Rule semicircle | 1.857 | 3.757 | 6.225 | 13.366 |
| Medoid trajectory | **0.055** | **0.089** | **0.443** | **0.788** |

<sub>Emergent bulb U-turn geometry compared against rigid rule-based semicircles. Medoid extraction reduces average displacement error by 34x on J1 and 14x on the 108-trip benchmark.</sub>

### Controlled Degradation Sweeps

- **Pitch jitter and paint wear** — Across camera pitch jitter from 0 to 1.2 deg and paint wear up to 50%, EKF lateral error remains between 0.043 and 0.159 m.
- **GPS drift** — As initial error rises to 4.5 m and 28 deg, SemanticGeoTransformer holds 84.1% to 88.6% recall while Semantic ICP drops from 93.2% to 25.0%.
- **Illegal lane changes** — Under 20% violating trips during construction redraw, active-phase topology F1 holds at 0.800 versus 0.667 for the position-only baseline.

## Diagnostic Figures

<p align="center">
  <img src="docs/figures/fig_l1_1_cpp_perf_and_recall_progression.png" width="100%" alt="C++20 operator scaling, wall-clock speedup, urban benchmark recall progression, and 844.2 km connected road graph">
</p>

<p align="center">
  <img src="docs/figures/fig_l1_2_global_local_rules_and_purification.png" width="100%" alt="Turning-chord purification, equal-arm Huber recentering, center error CDF, and subgroup accuracy bars">
</p>

<p align="center">
  <img src="docs/figures/fig_p2_1_sd_to_3d_procedural_roam.png" width="100%" alt="Urban junction seed lifted into procedural 3D meshes and consistent Z-buffered front-camera frames">
</p>

<p align="center">
  <img src="docs/figures/fig_p2_3_geotrans_ackermann_topology.png" width="100%" alt="Cloud submap registration, heading MeanShift topology extraction, and emergent Ackermann bulb U-turn">
</p>

<details>
<summary><b>More Diagnostics — Closed-Loop BEV Mapping & Controlled Degradation Sweeps</b></summary>
<p align="center">
  <img src="docs/figures/fig_p2_2_roadmap_3d_cam_closed_loop.png" width="100%" alt="J2 oblique canyon PGO, contour compression, and J3 construction-zone lane redraw forgetting">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_4_custom_benchmark_knob_sweeps.png" width="100%" alt="Controlled degradation sweeps for camera pitch and paint wear, GPS drift, and illegal lane-change violations">
</p>
</details>

## Quick Start

```bash
git clone https://github.com/DistantHill/roadnet-hdmap.git && cd roadnet-hdmap
```

### C++20 Macro Engine

Requires a C++20 compiler such as GCC 11+ or Clang 14+ and CMake 3.20+. OpenMP is auto-detected; pass `-DROADNET_WITH_OPENMP=OFF` for the `std::thread` fallback. Parquet is off by default (`-DROADNET_WITH_PARQUET=OFF`); built-in RFC-4180 CSV, GeoJSON, and JSON I/O are used instead.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure

# Run the built-in 5-stage synthetic corridor demo (~11 ms) and export GeoJSONs
./cpp/build/roadnet_l1_cli --generate-demo-corridor --output-dir demo_out
```

Supported CLI flags: `--input-csv <path>`, `--output-dir <path>`, `--preset <v42|v41>`, `--generate-demo-corridor`, `--threads <N>`, `-h/--help`.

### Python Lane-Level Mapping & 3D Benchmark

```bash
# 1. Create an isolated Python 3.11 environment with CPU dependencies
bash scripts/create_dedicated_venv.sh   # Windows: pwsh -File scripts/create_dedicated_venv.ps1

# 2. Optional: install PyTorch matching your CUDA toolkit for neural submap registration
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu121

# 3. Run unit and integration tests (31 passed with CUDA + datasets; 25 passed, 6 skipped on CPU-only)
.venv/bin/python -m pytest tests -q

# 4. Run standalone demos (Demo 2 trains briefly from scratch in ~30 s if no checkpoint is passed)
.venv/bin/python demos/demo1_intersection_topology.py
.venv/bin/python demos/demo2_cloud_alignment.py
.venv/bin/python demos/demo3_roadmap_ipm_compression.py
.venv/bin/python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

External dataset tests for Argoverse-2 and Kashiwanoha Lanelet2 are skipped automatically when absent; set `ROADNET_SCALE_DATA_ROOT` to point to a local dataset bundle. Pre-trained PyTorch checkpoints are excluded from git and can be passed via `--ckpt <path>`.

## Acknowledgments

The lane-level semantic mapping, cloud `SE(2)` registration, and geometry-driven intersection topology modules draw inspiration from Qin et al., *RoadMap* (ICRA 2021, `arXiv:2106.02527`) and *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario* (IEEE RA-L 2023), as well as *GeoTransformer* (CVPR 2022).

## License

Released under the [MIT + No Capture License](LICENSE), SPDX `LicenseRef-MITNC-1.1`. It is source-available and not OSI-approved.
