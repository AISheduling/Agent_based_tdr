"""Multi-object projects assembled from template families."""

from nir_project.project.building import (
    FLOOR_FAMILY,
    ROOF_FAMILY,
    Project,
    ProjectObject,
    ProjectOperation,
    build_project,
    check_project,
    load_config,
    load_families,
    object_of,
)

__all__ = [
    "FLOOR_FAMILY",
    "ROOF_FAMILY",
    "Project",
    "ProjectObject",
    "ProjectOperation",
    "build_project",
    "check_project",
    "load_config",
    "load_families",
    "object_of",
]
