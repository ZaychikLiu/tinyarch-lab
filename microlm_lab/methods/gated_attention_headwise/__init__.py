"""One sigmoid output gate per query head, explicitly optimized with AdamW."""

from microlm_lab.methods.gated_attention import (
    check as check,
)
from microlm_lab.methods.gated_attention import (
    config_overrides as config_overrides,
)
from microlm_lab.methods.gated_attention import (
    init as init,
)
from microlm_lab.methods.gated_attention import (
    mixer as mixer,
)
