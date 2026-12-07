---
title: μP 坐标迁移检查
description: 验证 Standard Parameterization (SP) 与 μP 在宽度缩放时的激活与 Logit 尺度不变性。
---

```bash
python3 -m tinyarch_lab mup-check --preset dense_gqa
```

`run_coordinate_check()` 默认在 `widths = (64, 128, 256, 512)` 宽度梯度上记录隐层 `act_rms`、更新步幅 `delta_h_rms` 与输出 `logit_rms` 随对数宽度的斜率（理想 μP 迁移斜率接近于 `0`）。`apply_completep_scaling()` 与 `verify_hp_transfer_grid()` 进一步扩展宽度与深度联合迁移（`alpha_depth`），并在缩放时保持 `talking_heads` 等 `gate_1d` 参数的单位阵初始化。
