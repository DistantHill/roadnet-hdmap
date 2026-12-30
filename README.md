<div align="center">
  <h1>RoadNet-HDMap</h1>
  <p>From noisy GPS trajectories to procedural 3D scenes and lane-level semantic maps</p>
  <p>
    <a href="#macro-engine-c20"><img src="https://img.shields.io/badge/Engine-C%2B%2B20%20Zero%20Deps-1D5B9B.svg" alt="C++20 Zero Deps"></a>
    <a href="#python-mapping--3d-benchmark"><img src="https://img.shields.io/badge/Python-3.10%2B-1D5B9B.svg" alt="Python 3.10+"></a>
    <a href="#python-mapping--3d-benchmark"><img src="https://img.shields.io/badge/PyTorch-CUDA%20Optional-1F7A5C.svg" alt="PyTorch CUDA Optional"></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-CTest%206%20%7C%20Pytest%2032%20passed-1F7A5C.svg" alt="Tests"></a>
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

RoadNet-HDMap reconstructs continuous standard-definition road graphs from raw vehicle GPS traces and closes the loop down to lane-level semantic maps inside a procedural 3D benchmark. A zero-dependency C++20 engine feeds real urban junction skeletons into a kinematic front-camera simulator to validate on-vehicle mapping, cloud submap registration, and multi-trip topology extraction.

**Stack**: C++20 + CMake in `src/cpp/` · Python + PyTorch + Open3D in `src/python/crowdsourced_map/` · Standalone offline WebGL viewer in `outputs/scene4_sd3d/`.

## System Pipeline

```mermaid
flowchart LR
    A[Raw GPS Traces] --> B[Macro Road-Network Engine]
    B --> C[Urban Junction Seeds]
    C --> D[Procedural 3D Benchmark]
    D --> E[Rendered Camera Frames]
    E --> F[On-Vehicle BEV Mapping and EKF]
    E --> G[Cloud SE2 Submap Alignment]
    E --> H[Intersection Topology]
```

<p align="center">
  <img src="docs/media/l1_sdmap_pipeline_showcase.gif" width="100%" alt="RoadNet macro road-network pipeline from raw GPS trajectories to an 844.2 km connected road graph">
</p>

The system is organized into four cohesive layers sharing unified metric coordinates and semantic schemas:

1. **Macro SD Road-Network Engine** — A 10 m directional saturation grid bounds crossing-pair density in busy corridors while turning-point bypass retains sparse rural branches. Local deflection and crossing-angle gates strip shortcut chords, recursive splitting with equal-arm Huber recentering removes arterial center drift, and hash-indexed relative-coordinate fitting with locked junction endpoints scales cleanly across full-county road networks.
2. **Procedural SD-to-3D Closed-Loop Benchmark** — Real junction skeletons are lofted into metric 3D road geometry with median islands, skewed arterial canyons, and dynamic work-zone assets. Simulated Ackermann vehicles render synchronized RGB and semantic camera frames without external rendering dependencies.
3. **On-Vehicle Semantic Mapping & Localization** — Front-camera semantics project into near-field BEV grids, fuse across passes with exponential decay to clear obsolete work-zone markings, compress into vector contours, and constrain localization through pose-graph optimization plus semantic ICP and EKF filtering.
4. **Cloud Submap Alignment & Intersection Topology** — A two-stage geometric neural aligner trained at multi-city scale enforces SE(2) and PCA-sign invariance with optimal transport matching for cross-trip alignment on modest edge memory. Aligned trajectories are clustered by heading with temporal decay filtering and distilled into smooth Medoid reference lines that preserve realistic turning geometry.

## Benchmarks

Procedural scenarios extrude real urban junctions in `EPSG:32649` and evaluate every downstream module on rendered front-camera frames and Ackermann trajectories:

- **J1** — Asymmetric crossroad combining a 6-lane arterial and a 2-lane branch with a raised median island and bulb U-turn flow.
- **J2** — Skewed 66.3 deg arterial junction inside a 213.8 m urban canyon with 76 GNSS-blackout frames.
- **J3** — 20-pass lane-redraw work zone introducing construction cones and yellow diversion markings starting at pass 7.

GitHub renders `.html` files as source. Clone the repository and open `outputs/scene4_sd3d/sd3d_roam_viewer.html` locally to orbit J1 through J3, toggle work-zone assets, and replay Ackermann drives with no external CDN.

### Macro Road-Network Engine

| Method | F1 ↑ | Recall % ↑ | Center P50 m ↓ |
| :--- | :---: | :---: | :---: |
| Clustering baseline | 0.683 | 57.0 | 19.5 |
| With cluster splitting | 0.821 | 78.0 | 18.7 |
| With directional saturation | 0.900 | **94.0** | 12.37 |
| RoadNet | **0.930** | 93.0 | **8.56** |

<sub>Evaluated on 97 observable junctions from the 100-junction urban benchmark; RoadNet achieves 93.0% precision.</sub>

| Method | Detect s ↓ | Clip s ↓ | Oversized Clusters ↓ | Max Cluster m ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Clustering baseline | >285.5 | >300 | 13 | 2,429 |
| RoadNet | **6.39** | **9.98** | **0** | **<300** |

<sub>Oversized clusters denote detected junction polygons spanning more than 300 m.</sub>

| Variant | Detect s ↓ | Continuous s ↓ | Peak RAM MiB ↓ | Crossing Pairs k ↓ | Center P50 m ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Without purification | 26.30 | 62.13 | 1,085 | 1,760 | 12.37 |
| RoadNet | **6.39** | **42.35** | **655.5** | **178.9** | **8.56** |

<sub>Purification ablation on the 41.2 km² urban core, 3-day window that yields the 844.2 km connected graph shown above.</sub>

| Junction Subgroup | Before P50 m ↓ | RoadNet P50 m ↓ |
| :--- | :---: | :---: |
| High flow imbalance | 24.94 | **8.28** |
| Dense intersections | 30.50 | **8.08** |

<sub>Subgroups cover junctions with at least 5:1 flow imbalance and at least 5,000 trajectory points.</sub>

| Scale | Rows M | Fit s ↓ | Total s ↓ | Detect RAM MiB ↓ | Total km ↑ | Giant Comp % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Urban core, 15-day | 8.83 | 91.7 | 323.0 | 1,825.7 | 2,342.8 | 99.92 |
| Multi-corridor, 7-day | 6.72 | 68.6 | 188.1 | 1,590.8 | 2,878.5 | 99.82 |
| Full county, 6-day | 22.38 | 295.1 | 790.7 | 3,739.0 | 14,381.6 | 99.77 |

<sub>Continuous reconstruction across multi-day 41.2 km² urban core, multi-corridor, and 1,245.2 km² full-county real GPS workloads with zero endpoint drift.</sub>

| Full-County Outcome | Value |
| :--- | :---: |
| Reconstructed road edges | 38,814 |
| Confirmed junctions | 4,889 |
| False cuts across 54 overpasses | 0 |
| Rural turns retained of 25 | 25 |

<sub>Topological integrity summary for the 6-day full-county graph and companion rural/overpass validation slices.</sub>

| Database Query Strategy | Hotspot Latency s ↓ |
| :--- | :---: |
| Unindexed baseline | 2.56 |
| Streaming PostGIS index | **1.49** |

<sub>Spatial hotspot grid ingestion latency measured on PostgreSQL/PostGIS, a 41.6% reduction.</sub>

### On-Vehicle Semantic Mapping & Localization

| Scenario | Length m | Odom RMSE m ↓ | PGO RMSE m ↓ | Drift Reduction % ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Synthetic corridor | 1,200 | 3.60 | **0.215** | 94.0 |
| Oblique urban canyon | 213.8 | 4.47 | **0.974** | 78.2 |

<sub>Pose-graph optimization RMSE inside GNSS-blackout windows.</sub>

| Scenario | Footprint KB/km ↓ | Ratio vs F32 ↑ | Odom Lat Mean m ↓ | EKF Lat Mean m ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Synthetic corridor | 18.8 | 21.6 | 50.55 | **0.064** |
| Oblique urban canyon | 12.2 | 90.4 | 9.27 | **0.636** |
| Argoverse-2 urban | 22.0 | 24.5 | 0.82 | **0.054** |

<sub>Contour-compressed vector map footprint against float32 point clouds and mean lateral localization error via semantic ICP and EKF.</sub>

| Fusion Policy | Obsolete Marking % ↓ | New Diversion % ↑ | EKF Lat Mean m ↓ |
| :--- | :---: | :---: | :---: |
| Static accumulation | 46.2 | 99.6 | **0.016** |
| Decay voting | **0.0** | 99.6 | 0.027 |

<sub>20-pass lane redraw evaluation on J3 with cones and diversion markings added at pass 7; five-class decay voting clears obsolete markings by pass 11.</sub>

### Cloud Submap Alignment

| Model | Blind Recall % ↑ | Skewed Urban % ↑ | Temporal Drift % ↑ | Median RTE mm ↓ | Flow ADE m ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Initial cloud baseline | 67.14 | 8.93 | 50.00 | 5.0 | 3.551 |
| Fine-grid ablation | 77.86 | 26.79 | 62.50 | 3.8 | 1.250 |
| Released model | **85.48** | **51.79** | **70.45** | **3.2** | **0.796** |

<sub>Zero-shot cross-city evaluation on unseen Argoverse-2 and Kashiwanoha Lanelet2 intersections at 0.5 m and 3.0 deg thresholds, plus non-rigid temporal drift pairs.</sub>

| Model | Overlap-Drift Stress Recall % ↑ |
| :--- | :---: |
| Initial cloud baseline | 65.4 |
| Released model | **79.9** |

<sub>Recall under combined low-overlap and initial-pose drift perturbations.</sub>

| End-to-End Benchmark | Recall % ↑ | Mean RTE cm ↓ | Median Yaw deg ↓ | Peak VRAM MiB ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Procedural J1 closed loop | 100.0 | 1.82 | 0.014 | 323.8 |

<sub>Closed-loop J1 registration on a 4 GB edge GPU within a 350 MiB memory budget.</sub>

| Deployment Tier | Precision | Throughput pairs/s ↑ | Peak VRAM MiB ↓ |
| :--- | :---: | :---: | :---: |
| Edge 4 GB, single-pair | FP32 | 25.3 | **323.7** |
| Workstation 24 GB | BF16 | 238.2 | 10,227.1 |
| Server 32 GB | BF16 | **511.5** | 10,227.1 |

<sub>Standalone registration inference benchmark across representative compute tiers using 192 source and 320 target superpoints.</sub>

### Intersection Topology & U-Turn Geometry

| Method | Multi-Trip Precision % ↑ | Multi-Trip F1 ↑ | J1 Precision % ↑ | J1 F1 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Position-only baseline | 58.3 | 0.737 | 62.5 | 0.769 |
| Heading MeanShift with decay | **100.0** | **1.000** | **100.0** | **0.889** |

<sub>Connectivity recovery on the multi-trip benchmark with 5% illegal lane changes and on aligned Ackermann drives in J1.</sub>

| Real-World Dataset | Precision % ↑ | Recall % ↑ | F1 ↑ |
| :--- | :---: | :---: | :---: |
| Argoverse-2 urban | 100.0 | 60.0 | 0.750 |

<sub>Filtered intersection connectivity graph evaluated on real urban vehicle tracks.</sub>

| Method | J1 ADE m ↓ | J1 MDE m ↓ | Multi-Trip ADE m ↓ | Multi-Trip MDE m ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Rule semicircle | 1.857 | 3.757 | 6.225 | 13.366 |
| Medoid trajectory | **0.055** | **0.089** | **0.443** | **0.788** |

<sub>Emergent bulb U-turn reference lines compared against fixed rule-based semicircles.</sub>

### Controlled Degradation Sweeps

| Scenario | Pitch Range deg | Paint Wear % | EKF Lat Min m ↓ | EKF Lat Max m ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Pitch jitter and wear | 0–1.2 | 0–50 | 0.043 | 0.159 |

<sub>Front-camera calibration jitter and marking-wear sweep for on-vehicle EKF localization.</sub>

| Method | Recall Min % ↑ | Recall Max % ↑ |
| :--- | :---: | :---: |
| Semantic ICP | 25.0 | **93.2** |
| Neural submap aligner | **84.1** | 88.6 |

<sub>Initial error swept up to 4.5 m translation and 28 deg yaw; Semantic ICP drops from 93.2% to 25.0% while the baseline neural aligner holds steady.</sub>

| Method | Active-Phase F1 ↑ |
| :--- | :---: |
| Position-only baseline | 0.667 |
| Heading MeanShift with decay | **0.800** |

<sub>Topology recovery evaluated under 20% violating trips during construction-zone lane redraw.</sub>

## Diagnostic Figures

<p align="center">
  <img src="docs/figures/fig_l1_1_cpp_perf_and_recall_progression.png" width="100%" alt="C++20 operator scaling, wall-clock speedup, urban benchmark recall progression, and connected road graph">
</p>

<p align="center">
  <img src="docs/figures/fig_l1_2_global_local_rules_and_purification.png" width="100%" alt="Trajectory purification, equal-arm Huber recentering, center error CDF, and subgroup accuracy bars">
</p>

<p align="center">
  <img src="docs/figures/fig_l1_3_fuping_15d_county_scaling.png" width="100%" alt="Full-county C++20 scaling, corridor fitting speedup, and detection peak memory reduction">
</p>

<p align="center">
  <img src="docs/figures/fig_l2_c2f_cloud_scaling_and_ablations.png" width="100%" alt="Coarse-to-fine SE2 alignment ablations, cross-city recall, drift stress matrix, and inference memory scaling">
</p>

<p align="center">
  <img src="docs/figures/fig_p2_1_sd_to_3d_procedural_roam.png" width="100%" alt="Urban junction seed lifted into procedural 3D meshes and Z-buffered front-camera frames">
</p>

<p align="center">
  <img src="docs/figures/fig_p2_3_geotrans_ackermann_topology.png" width="100%" alt="Cloud submap registration, heading MeanShift topology extraction, and emergent Ackermann bulb U-turn">
</p>

<details>
<summary><b>More Diagnostics — Closed-Loop BEV Mapping & Controlled Degradation Sweeps</b></summary>
<p align="center">
  <img src="docs/figures/fig_p2_2_roadmap_3d_cam_closed_loop.png" width="100%" alt="Oblique canyon PGO, contour compression, and construction-zone lane redraw forgetting">
</p>
<p align="center">
  <img src="docs/figures/fig_p2_4_custom_benchmark_knob_sweeps.png" width="100%" alt="Controlled degradation sweeps for camera pitch and paint wear, GPS drift, and illegal lane-change violations">
</p>
</details>

## Quick Start

```bash
git clone https://github.com/DistantHill/roadnet-hdmap.git && cd roadnet-hdmap
```

### Macro Engine (C++20)

Requires a C++20 compiler such as GCC 11+ or Clang 14+ and CMake 3.20+. OpenMP is detected automatically, with a standard thread fallback via `-DROADNET_WITH_OPENMP=OFF`. Built-in RFC-4180 CSV, GeoJSON, and JSON I/O require zero external libraries.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Run the built-in synthetic corridor demo and export GeoJSON layers
./build/src/cpp/roadnet_l1_cli --generate-demo-corridor --output-dir demo_out
# Custom input: ./build/src/cpp/roadnet_l1_cli --input-csv <path> --output-dir <dir> --threads <N>
```

Standalone builds directly against `src/cpp` are also supported with `cmake -S src/cpp -B build`. Run `--help` on the CLI binary to inspect all options.

### Python Mapping & 3D Benchmark

```bash
# 1. Install the package in editable mode (or run scripts/create_dedicated_venv.sh for an isolated .venv)
pip install -e .

# 2. Optional: install CUDA-enabled PyTorch for neural submap registration
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Run the verification suite (external-dataset tests skip automatically when absent)
pytest tests -q

# 4. Run standalone demos
python demos/demo1_intersection_topology.py
python demos/demo2_cloud_alignment.py
python demos/demo3_roadmap_ipm_compression.py
python demos/demo4_sd_to_3d_procedural_benchmark.py --output-dir outputs/scene4_sd3d --fig-dir docs/figures
```

Pre-trained weights are excluded from git history to keep clones lightweight. Download the published coarse-to-fine registration checkpoint from the [v0.2.0 Release](https://github.com/DistantHill/roadnet-hdmap/releases/tag/v0.2.0) and load it directly with `load_checkpoint`:

```python
from crowdsourced_map.cloud_alignment import SemanticGeoTransformerC2FRunner

runner = SemanticGeoTransformerC2FRunner.load_checkpoint("path/to/checkpoint.pt")
```

Set `ROADNET_SCALE_DATA_ROOT` to point to a local Argoverse-2 and Kashiwanoha Lanelet2 bundle if running the external-dataset tests.

## Acknowledgments

The lane-level semantic mapping, cloud SE(2) registration, and geometry-driven intersection topology modules draw inspiration from Qin et al., *RoadMap* (ICRA 2021, `arXiv:2106.02527`), *Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario* (IEEE RA-L 2023), and *GeoTransformer* (CVPR 2022).

## License

Released under the [MIT + No Capture License](LICENSE), SPDX `LicenseRef-MITNC-1.1`. It is source-available and not OSI-approved.
