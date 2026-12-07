"""Agent-facing local research gym with atomic budgets and signed evidence."""

from .isolation import (
    build_docker_command,
    docker_image_available,
    filtered_docker_host_env,
    probe_isolation_capabilities,
    validate_gpu_resources,
)
from .ledger import BudgetLedger
from .packaging import package_candidate, sign_evidence, verify_evidence
from .sandbox import ExecutionSandbox
from .server import GymController, compare_against_noise_floor

__all__ = [
    "BudgetLedger",
    "ExecutionSandbox",
    "GymController",
    "build_docker_command",
    "compare_against_noise_floor",
    "docker_image_available",
    "filtered_docker_host_env",
    "package_candidate",
    "probe_isolation_capabilities",
    "sign_evidence",
    "validate_gpu_resources",
    "verify_evidence",
]
