"""Crowdsourced HD map update demo package.

Modular interview-oriented skeleton reproducing:
- Paper 1: RoadMap (ICRA 2021, arXiv:2106.02527)
- Paper 2: Traffic Flow-Based Crowdsourced Mapping in Complex Urban Scenario
  (IEEE RA-L 2023)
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
