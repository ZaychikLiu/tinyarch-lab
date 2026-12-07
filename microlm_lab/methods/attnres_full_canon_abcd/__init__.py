"""Full-depth attention residuals with Canon A/B/C/D causal convolutions."""

from microlm_lab.methods.attnres_canon_abcd import (
    block as block,
)
from microlm_lab.methods.attnres_canon_abcd import (
    ffn as ffn,
)
from microlm_lab.methods.attnres_canon_abcd import (
    frozen as frozen,
)
from microlm_lab.methods.attnres_canon_abcd import (
    init as init,
)
from microlm_lab.methods.attnres_canon_abcd import (
    mixer as mixer,
)

config_overrides = {"residual": "attnres", "canon_abcd": True, "ffn": "relu2"}
