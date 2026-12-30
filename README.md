<div align="center">
  <h1>RoadNet-HDMap</h1>
  <p>From city-scale GPS trajectories to procedural 3D scenes and lane-level semantic maps</p>
  <p>
    <a href="#c20-macro-engine"><img src="https://img.shields.io/badge/Engine-C%2B%2B20%20Zero%20Deps-1D5B9B.svg" alt="C++20 Zero Deps"></a>
    <a href="#python-lane-level-mapping--3d-benchmark"><img src="https://img.shields.io/badge/Python-3.11%2B-1D5B9B.svg" alt="Python 3.11+"></a>
    <a href="#python-lane-level-mapping--3d-benchmark"><img src="https://img.shields.io/badge/PyTorch-CUDA%20Optional-1F7A5C.svg" alt="PyTorch CUDA Optional"></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-CTest%206%20%7C%20Pytest%2035-1F7A5C.svg" alt="Tests"></a>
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

- **Macro Road-Network Engine** — Standalone zero-dependency C++20 pipeline in [`cpp/`](cpp/) turning raw freight GPS into connected GeoJSON road graphs with built-in CSV and JSON I/O, hash-indexed corridor fitting, and county-scale memory compaction.
- **Procedural SD-to-3D Simulator** — Real urban junction seeds lofted into glTF meshes, Z-buffered pinhole camera frames, Ackermann vehicle motion, and a standalone WebGL viewer.
- **Crowdsourced Lane-Level Mapping** — Compact BEV contour compression, GNSS-denied pose-graph optimization, semantic EKF localization, coarse-to-fine `SE(2)` neural submap registration, and multi-trip intersection topology recovery.

## System Pipeline

```mermaid
flowchart LR
    A[Raw GPS Traces] --> B[Macro Road-Network Engine]
    B --> C[Urban Junction Seeds]
    C --> D[Procedural 3D Simulator]
    D --> E[Rendered Camera Frames]
    E --> F[BEV Mapping and EKF]
    E --> G[Coarse-to-Fine SE2 Registration]
    E --> H[Intersection Topology]
```

<p align="center">
  <img src="docs/media/l1_sdmap_pipeline_showcase.gif" width="100%" alt="RoadNet macro road-network pipeline from raw GPS trajectories to an 844.2 km connected road graph">
</p>

The macro engine runs in four stages:

1. **Directional Saturation & Streaming Spatial Index** — A 10 m by 12-direction grid capped at 12 tracks per bin, paired with a 36-bit AABB mask and 2 m superpoint DBSCAN, bounds crossing-pair and clustering cost to a constant plateau in dense corridors, while turning-point bypass retains sparse rural branches.
2. **Turning-Chord & Crossing-Angle Purification** — A 3-point local deflection gate under 20 deg combined with a decoupled 60 deg crossing-pair gate removes 287,825 shortcut chords, cutting crossing candidates by 89.8% and speeding up junction detection by 4.12x.
3. **Mega-Cluster Splitting & Equal-Arm Huber Recentering** — Recursive Weiszfeld halving and corridor turn-peak splitting eliminate every cluster longer than 300 m, while equal topological weighting per straight approach arm removes main-to-branch center drift.
4. **Grade-Separated Gating & County-Scale Fitting** — Strict turn-connectivity gating prevents false cuts on highway overpasses, while hash-indexed corridor grouping, relative-coordinate Huber IRLS with locked intersection endpoints, and an `O(N)` pentadiagonal `LDL^T` smoother scale reconstruction to a full 1,245 km² county graph.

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

### Full-County Scaling & Bottleneck Fixes

Scaling the C++20 macro engine from a 41.2 km² urban core to a full 1,245.2 km² county across 1 to 15 days exposed two large-scale defects: IEEE-754 coordinate cancellation triggering a 1.0 µm network endpoint assertion on multi-day UTM slices, and `O(N_frag × N_groups)` corridor grouping timing out in Fit. Replacing linear scans with a `RouteKey` hash index, locking intersection endpoints with relative-coordinate Huber IRLS, widening the floating-point guard to 100 µm, compacting `sharp_turn_points` and saturation vectors in place, and streaming arm geometry eliminated both defects with exact 97-AOI parity.

| Workload | Rows M | Before Fit s ↓ | After Fit s ↓ | Before Detect MiB ↓ | After Detect MiB ↓ | Total km ↑ | Giant Comp % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A1 15d urban core | 8.83 | 144.6 | **91.7** | 2,016.4 | **1,825.7** | 2,342.8 | 99.92 |
| A2 7d multi-corridor | 6.72 | 115.4 | **68.6** | 1,600.6 | **1,590.8** | 2,878.5 | 99.82 |
| A4 6d full county | 22.38 | >1,800 | **295.1** | 4,715.1 | **3,739.0** | 14,381.6 | 99.77 |

<sub>All three workloads failed before the fix: A1 15d and A2 7d tripped the 1.0 µm endpoint assertion at 2.42 µm and 1.06 µm drift, while A4 6d timed out in Fit beyond 1,800 s. After the fix, all three complete cleanly with 0.000 µm drift: A1 15d in 323.0 s, A2 7d in 188.1 s, and A4 6d in 790.7 s with 38,814 edges and 4,889 junctions from 22.38M pure real GPS rows.</sub>

- **Directional saturation plateau** — High-frequency corridors with at least 12 supporting vehicles saturate at 73.5% on the urban core and 77.4% county-wide by day 6, making 3 to 6 days the cost-efficiency sweet spot for arterial topology.
- **15-day county boundary** — On 55.69M replay rows, Ingest finishes in 985.3 s and Refine in 162.9 s, while Detect advances through 79.0% of 45.70M segments under a 7.47 GiB host safety cap with zero swap activity.
- **Rural and overpass slices** — Turning-point bypass retains 25 of 25 low-frequency rural turns, and turn-connectivity gating triggers zero false cuts across 54 highway overpasses.
- **Database ingestion** — Streaming PostGIS hotspot grid queries drop latency by 41.6%, from 2.56 to 1.49 s.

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

### Cloud Coarse-to-Fine SE(2) Submap Registration

Training scaled from a 4 GB local prototype to dual cloud GPUs on a leak-free pool of 368 real urban intersections across 168 independent logs, pairing global rotation, forward-camera FOV wedge occlusion, marking wear, and non-rigid odometry bending augmentation with `BF16` optimization. Two-stage `SemanticGeoTransformerC2F` combines exact `SE(2)`- and 180-degree PCA-sign-invariant local patch encoding with pair-bias geometric attention and dustbin Sinkhorn optimal transport.

| Model | Voxel m | Params M | Blind 420 RR % ↑ | WDC RR % ↑ | Temporal 88 RR % ↑ | Median RTE mm ↓ | Flow ADE m ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Local synthetic baseline | 2.0 | — | 46.19 | — | — | 539.3 | 4.670 |
| Cloud 18-log baseline | 1.5 | — | 67.14 | 8.93 | 50.00 | 5.0 | 3.551 |
| C2F no-FOV ablation | 1.0 | 9.76 | 73.57 | — | 53.41 | 4.1 | 1.688 |
| C2F flagship full-loss | 1.0 | 9.76 | 77.86 | 26.79 | 62.50 | 3.8 | 1.250 |
| C2F 1.5 m full-loss | 1.5 | 5.54 | 82.62 | 33.93 | **72.73** | 3.3 | **0.738** |
| C2F 1.5 m pure-OT | 1.5 | 5.54 | **85.48** | **51.79** | 70.45 | **3.2** | 0.796 |

<sub>Zero-leakage evaluation across 420 pairs from 11 unseen Argoverse-2 validation logs and 4 Kashiwanoha Lanelet2 intersections at 0.5 m and 3.0 deg thresholds, plus 88 temporal non-rigid drift pairs. C2F 1.5 m pure-OT lifts skewed WDC recall by 5.80x over the 18-log baseline and raises 1,000-pair overlap-by-drift stress recall from 65.4% to 79.9%. Cells marked — were not measured in the legacy run.</sub>

| Hardware Tier | Precision | Batch | Throughput pairs/s ↑ | Fleet 5s Cap veh ↑ | Peak VRAM MiB ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GTX 1650 4 GB | FP32 | 1 | 25.3 | 127 | **323.7** |
| RTX 4090 24 GB | BF16 | 32 | 238.2 | 1,191 | 10,227.1 |
| RTX 5090 32 GB | BF16 | 32 | **511.5** | **2,557** | 10,227.1 |

<sub>Inference scaling with 192 source and 320 target superpoints. On GTX 1650, the deployed 21.2 MiB C2F 1.5 m pure-OT checkpoint executes end-to-end J1 SD-to-3D registration at 100.0% recall across all 54 packets, 1.82 cm mean translation error, 0.014 deg median rotation error, and 323.8 MiB peak VRAM under a 350 MiB edge budget. Cloud training at BF16 batch 32 peaks at 17,401.8 MiB allocated VRAM and 74.6 pairs/s on RTX 5090, while batch 64 exceeds 32 GB.</sub>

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
- **GPS drift** — As initial error rises to 4.5 m and 28 deg, the baseline neural aligner holds 84.1% to 88.6% recall while Semantic ICP drops from 93.2% to 25.0%.
- **Illegal lane changes** — Under 20% violating trips during construction redraw, active-phase topology F1 holds at 0.800 versus 0.667 for the position-only baseline.

## Diagnostic Figures

<p align="center">
  <img src="docs/figures/fig_l1_1_cpp_perf_and_recall_progression.png" width="100%" alt="C++20 operator scaling, wall-clock speedup, urban benchmark recall progression, and 844.2 km connected road graph">
</p>

<p align="center">
  <img src="docs/figures/fig_l1_2_global_local_rules_and_purification.png" width="100%" alt="Turning-chord purification, equal-arm Huber recentering, center error CDF, and subgroup accuracy bars">
</p>

<p align="center">
  <img src="docs/figures/fig_l1_3_fuping_15d_county_scaling.png" width="100%" alt="Full-county 1,245 km2 by 1 to 15 day C++20 scaling, bottleneck fixes, and Detect peak RSS reduction">
</p>

<p align="center">
  <img src="docs/figures/fig_l2_c2f_cloud_scaling_and_ablations.png" width="100%" alt="Dual-GPU RTX 4090 and 5090 coarse-to-fine SE2 training ablations, per-city recall, stress matrix, and 3-tier VRAM scaling">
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

# 3. Run unit and integration tests (35 passed with CUDA + datasets; 28 passed, 7 skipped on CPU-only)
.venv/bin/python -m pytest tests -q

# 4. Run standalone demos (Demo 2 trains briefly from scratch in ~30 s if no checkpoint is passed)
.venv/bin/python demos/demo1_intersection_topology.py
.venv/bin/python demos/demo2_cloud_alignment.py
.venv/bin/python demos/demo3_roadmap_ipm_compression.py
.venv/bin/python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

Pre-trained PyTorch checkpoints are excluded from git to keep the repository lightweight. The flagship `c2f_coarse15.pt` weights (21.2 MiB, SHA256 `652a3da157f673aba15c33e4c7dbaca2ab385dde15f0fe99a9996bc7ba6c1145`) are attached to GitHub Release [`v0.2.0`](https://github.com/DistantHill/roadnet-hdmap/releases/tag/v0.2.0) and load directly with `SemanticGeoTransformerC2FRunner.load_checkpoint("c2f_coarse15.pt")`. External dataset tests for Argoverse-2 and Kashiwanoha Lanelet2 skip automatically when absent; set `ROADNET_SCALE_DATA_ROOT` to point to a local dataset bundle.

## Acknowledgments

The lane-level semantic mapping, cloud `SE(2)` registration, and geometry-driven intersection topology modules draw inspiration from Qin et al., *RoadMap* (ICRA 2021, `arXiv:2106.02527`) and *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario* (IEEE RA-L 2023), as well as *GeoTransformer* (CVPR 2022).

## License

Released under the [MIT + No Capture License](LICENSE), SPDX `LicenseRef-MITNC-1.1`. It is source-available and not OSI-approved.
