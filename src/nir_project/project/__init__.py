"""Multi-object projects assembled from template families."""

from nir_project.project.binding import (
    AddedWork,
    Applied,
    AppliedEdge,
    Binding,
    WorkBinding,
    added_id,
    apply,
    true_binding,
)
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
from nir_project.project.rules import (
    CrossRule,
    RuleBase,
    load_cross_rules,
    load_rule_base,
    parse_cross_rules,
)

__all__ = [
    "FLOOR_FAMILY",
    "ROOF_FAMILY",
    "AddedWork",
    "Applied",
    "AppliedEdge",
    "Binding",
    "CrossRule",
    "Project",
    "ProjectObject",
    "ProjectOperation",
    "RuleBase",
    "WorkBinding",
    "added_id",
    "apply",
    "build_project",
    "check_project",
    "load_config",
    "load_cross_rules",
    "load_families",
    "load_rule_base",
    "object_of",
    "parse_cross_rules",
    "true_binding",
]
