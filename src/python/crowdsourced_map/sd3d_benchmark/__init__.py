"""Scheme A: L1 SD -> Procedural 3D Roamable Benchmark -> L2 Closed Loop."""

from crowdsourced_map.sd3d_benchmark.ackermann_traffic import (
    AckermannConfig,
    SimulatedTrip,
    generate_junction_trips,
    simulate_canyon_corridor_trip,
)
from crowdsourced_map.sd3d_benchmark.gltf_and_viewer import (
    export_scene_glb,
    export_offline_roam_viewer_html,
    validate_glb_bytes,
)
from crowdsourced_map.sd3d_benchmark.pinhole_renderer import (
    OCCLUDED_LABEL,
    RenderedFrame,
    extract_visible_road_pixels,
    make_ego_front_camera,
    render_front_camera_frame,
)
from crowdsourced_map.sd3d_benchmark.procedural_scene import (
    BuildingBox,
    ConeObstacle,
    JunctionSeed,
    MarkingPolygon,
    ProceduralScene3D,
    RoadArmSpec,
    VehicleBox,
    build_procedural_scene,
    load_fuping_l1_sd_seeds,
)

__all__ = [
    "AckermannConfig",
    "BuildingBox",
    "ConeObstacle",
    "JunctionSeed",
    "MarkingPolygon",
    "OCCLUDED_LABEL",
    "ProceduralScene3D",
    "RenderedFrame",
    "RoadArmSpec",
    "SimulatedTrip",
    "VehicleBox",
    "build_procedural_scene",
    "export_offline_roam_viewer_html",
    "export_scene_glb",
    "extract_visible_road_pixels",
    "generate_junction_trips",
    "load_fuping_l1_sd_seeds",
    "make_ego_front_camera",
    "render_front_camera_frame",
    "simulate_canyon_corridor_trip",
    "validate_glb_bytes",
]
