"""Crowdsourced lane-level semantic mapping, alignment, topology, and SD-to-3D benchmark.

Subsystems:
- L2-A On-Vehicle BEV Contour Semantic Mapping & Localization (``on_vehicle``)
- L2-B Cloud SE(2) Submap Registration & Trajectory Topology (``cloud_alignment``, ``topology``)
- SD-to-3D Procedural Roamable Benchmark (``sd3d_benchmark``)
"""

from crowdsourced_map.data_types import (
    IntersectionPolygon,
    LocalSubmapPacket,
    SEMANTIC_LABELS,
    SemanticLabel,
    SemanticPointCloud,
    TopologyGraph,
    Trajectory,
)

__all__ = [
    "SEMANTIC_LABELS",
    "SemanticLabel",
    "SemanticPointCloud",
    "Trajectory",
    "LocalSubmapPacket",
    "IntersectionPolygon",
    "TopologyGraph",
]

__version__ = "0.1.0"
