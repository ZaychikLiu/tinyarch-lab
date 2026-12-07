"""Per-device peak hardware specifications for roofline and memory analysis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    id: str
    name: str
    vendor: str
    memory_gb: float
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float = 0.0
    fp4_tflops: float = 0.0
    interconnect_bw_gb_s: float = 0.0
    interconnect_type: str = "unspecified"
    tdp_w: float = 0.0
    notes: str = ""
    l2_cache_mb: float = 0.0
    rdma_bw_gb_s: float = 50.0
    scale_up_domain: int = 8
    sfu_tflops: float | None = None
    spec_status: str = "shipping"

    @property
    def ridge_bf16(self) -> float:
        return self.bf16_tflops / self.hbm_bw_tb_s

    @property
    def ridge_fp8(self) -> float:
        return self.fp8_tflops / self.hbm_bw_tb_s

    @property
    def ridge_fp4(self) -> float:
        return self.fp4_tflops / self.hbm_bw_tb_s


HARDWARE_CATALOG: dict[str, HardwareSpec] = {
    h.id: h
    for h in (
        HardwareSpec(
            "a100_80gb",
            "A100 80GB",
            "NVIDIA",
            80,
            2.04,
            312,
            l2_cache_mb=40,
            interconnect_bw_gb_s=600,
            interconnect_type="NVLink",
        ),
        HardwareSpec(
            "h100_sxm",
            "H100 SXM",
            "NVIDIA",
            80,
            3.35,
            989,
            1979,
            l2_cache_mb=50,
            interconnect_bw_gb_s=900,
            interconnect_type="NVLink",
        ),
        HardwareSpec(
            "h200_sxm",
            "H200 SXM",
            "NVIDIA",
            141,
            4.80,
            989,
            1979,
            l2_cache_mb=50,
            interconnect_bw_gb_s=900,
            interconnect_type="NVLink",
        ),
        HardwareSpec(
            "h20_96gb",
            "H20 96GB",
            "NVIDIA",
            96,
            4.00,
            148,
            296,
            l2_cache_mb=50,
            interconnect_bw_gb_s=900,
            interconnect_type="NVLink",
        ),
        HardwareSpec("b200_sxm", "B200 SXM", "NVIDIA", 192, 8.00, 2250, 4500, 9000, 1800, "NVLink", l2_cache_mb=126),
        HardwareSpec(
            "gb200_nvl72",
            "GB200 NVL72 (per GPU)",
            "NVIDIA",
            192,
            8,
            2500,
            5000,
            10000,
            1800,
            "NVLS",
            l2_cache_mb=126,
            scale_up_domain=72,
        ),
        HardwareSpec(
            "gb300_nvl144",
            "GB300 NVL144 (per GPU)",
            "NVIDIA",
            288,
            8,
            2500,
            5000,
            15000,
            1800,
            "NVLS",
            l2_cache_mb=126,
            scale_up_domain=144,
        ),
        HardwareSpec(
            "vera_rubin_nvl72",
            "Vera Rubin NVL72 (per GPU)",
            "NVIDIA",
            288,
            22.0,
            2500,
            5000,
            25000,
            3600,
            "NVLink6",
            scale_up_domain=72,
            spec_status="announced_spec",
            notes="Announced Vera Rubin NVL72 per-GPU dense spec (HBM4, NVLink 6).",
        ),
        # ICI values are converted from gigabits/s to decimal gigabytes/s.
        HardwareSpec(
            "tpu_v5p",
            "Google TPU v5p",
            "Google",
            95,
            2.76,
            459,
            interconnect_bw_gb_s=600,
            interconnect_type="ICI",
            scale_up_domain=8960,
            notes="Google TPU v5p per-chip spec (HBM2e, 3D-torus 8,960-chip ICI pod).",
        ),
        HardwareSpec(
            "tpu_v6e",
            "Google TPU v6e Trillium",
            "Google",
            32,
            1.64,
            918,
            interconnect_bw_gb_s=400,
            interconnect_type="ICI",
            scale_up_domain=256,
            notes="Google TPU v6e Trillium per-chip spec (HBM2e, 2D-torus 256-chip ICI pod).",
        ),
        HardwareSpec(
            "tpu_v7_ironwood",
            "Google TPU v7 Ironwood",
            "Google",
            192,
            7.38,
            2307,
            4614,
            interconnect_bw_gb_s=1200,
            interconnect_type="ICI",
            scale_up_domain=256,
            spec_status="announced_spec",
            notes="Announced Google TPU v7 Ironwood per-chip spec (HBM3e, 9.6 Tbps ICI).",
        ),
        HardwareSpec(
            "mi300x",
            "AMD Instinct MI300X",
            "AMD",
            192,
            5.3,
            1307,
            2614,
            interconnect_bw_gb_s=896,
            interconnect_type="Infinity Fabric",
            l2_cache_mb=256,
            notes="Infinity Cache used as last-level cache capacity.",
        ),
        HardwareSpec(
            "mi355x",
            "AMD Instinct MI355X",
            "AMD",
            288,
            8.0,
            2500,
            5000,
            10000,
            interconnect_bw_gb_s=1075,
            interconnect_type="Infinity Fabric",
            l2_cache_mb=256,
            notes="Rounded dense peaks; Infinity Cache as last-level capacity.",
        ),
        HardwareSpec(
            "rtx_5090",
            "RTX 5090",
            "NVIDIA",
            32,
            1.79,
            209,
            419,
            838,
            128,
            "PCIe5",
            notes="GDDR7; BF16 field uses supplied FP16 peak.",
        ),
        HardwareSpec(
            "apple_m4_max",
            "Apple M4 Max",
            "Apple",
            128,
            0.546,
            45,
            interconnect_type="Unified SoC",
            notes="Unified memory; BF16 field uses FP16 peak; shared with OS.",
        ),
        HardwareSpec(
            "apple_m3_ultra",
            "Apple M3 Ultra",
            "Apple",
            512,
            0.819,
            54,
            interconnect_type="Unified SoC",
            notes="Unified memory; BF16 field uses FP16 peak; shared with OS.",
        ),
    )
}
