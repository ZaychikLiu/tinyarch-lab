"""One sigmoid output gate per query head, explicitly optimized with AdamW."""

from tinyarch_lab.methods.gated_attention import (
    check as check,
)
from tinyarch_lab.methods.gated_attention import (
    config_overrides as config_overrides,
)
from tinyarch_lab.methods.gated_attention import (
    init as init,
)
from tinyarch_lab.methods.gated_attention import (
    mixer as mixer,
)
