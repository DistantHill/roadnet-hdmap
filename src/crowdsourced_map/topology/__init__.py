"""Pure-geometry, unsupervised intersection topology generation (Paper 2 Sec III-C)."""

from crowdsourced_map.topology.flow_grouping import (
    FlowGroupingConfig,
    GroupedFlows,
    TruncatedFlow,
    group_endpoints_meanshift,
    truncate_flows_by_polygon,
)
from crowdsourced_map.topology.graph_and_refline import (
    GraphBuilderConfig,
    build_topology_graph,
    compute_baseline_rule_reflines,
    fit_rule_based_reference_xy,
    select_medoid_trajectory,
)
from crowdsourced_map.topology.intersection_polygon import (
    PolygonExtractionConfig,
    clip_polyline_to_polygon,
    extract_intersection_polygon,
    points_in_polygon,
    polygon_area_m2,
    segment_polygon_entry_exit,
)

__all__ = [
    "PolygonExtractionConfig",
    "extract_intersection_polygon",
    "points_in_polygon",
    "polygon_area_m2",
    "segment_polygon_entry_exit",
    "clip_polyline_to_polygon",
    "FlowGroupingConfig",
    "TruncatedFlow",
    "GroupedFlows",
    "truncate_flows_by_polygon",
    "group_endpoints_meanshift",
    "GraphBuilderConfig",
    "build_topology_graph",
    "select_medoid_trajectory",
    "fit_rule_based_reference_xy",
    "compute_baseline_rule_reflines",
]
