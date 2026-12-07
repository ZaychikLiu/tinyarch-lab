"""Agent-facing local research gym with atomic budgets and signed evidence."""

from .client import GymClient
from .isolation import (
    build_docker_command,
    docker_image_available,
    filtered_docker_host_env,
    probe_isolation_capabilities,
    validate_gpu_resources,
    validate_tpu_resources,
)
from .ledger import BudgetLedger
from .packaging import package_candidate, sign_evidence, verify_evidence
from .profiles import (
    EXECUTION_PROFILES,
    CommandHookExecutor,
    ExecutionProfile,
    SubprocessTrainExecutor,
    get_execution_profile,
)
from .sandbox import ExecutionSandbox
from .server import GymController, compare_against_noise_floor
from .store import ArenaStore

__all__ = [
    "ArenaStore",
    "BudgetLedger",
    "CommandHookExecutor",
    "EXECUTION_PROFILES",
    "ExecutionProfile",
    "ExecutionSandbox",
    "GymClient",
    "GymController",
    "SubprocessTrainExecutor",
    "build_docker_command",
    "compare_against_noise_floor",
    "docker_image_available",
    "filtered_docker_host_env",
    "get_execution_profile",
    "package_candidate",
    "probe_isolation_capabilities",
    "sign_evidence",
    "validate_gpu_resources",
    "validate_tpu_resources",
    "verify_evidence",
]
