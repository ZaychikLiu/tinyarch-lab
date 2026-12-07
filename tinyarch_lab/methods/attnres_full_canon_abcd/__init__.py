"""Full-depth attention residuals with Canon A/B/C/D causal convolutions."""

from tinyarch_lab.methods.attnres_canon_abcd import (
    block as block,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    ffn as ffn,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    frozen as frozen,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    init as init,
)
from tinyarch_lab.methods.attnres_canon_abcd import (
    mixer as mixer,
)

config_overrides = {"residual": "attnres", "canon_abcd": True, "ffn": "relu2"}
