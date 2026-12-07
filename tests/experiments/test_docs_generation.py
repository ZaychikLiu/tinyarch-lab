"""Generated documentation remains bilingual and deployable as exports evolve."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("docs_generate", ROOT / "docs/scripts/generate.py")
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


@pytest.fixture
def exports():
    return generator.load_json("benchmark_data.json"), generator.load_json("research_atlas.json")


def test_notes_rounding_chart_routes_and_preset_links(exports):
    bench, atlas = exports
    bench["isoflop"]["anchor_flops_per_token"] = 1234.75
    for zh, language in [(False, "en"), (True, "zh")]:
        page = generator.leaderboard_page(bench, atlas, zh=zh)
        assert ":::note\n" in page and "\n:::\n" in page
        assert "> [!NOTE]" not in page
        assert "`1,235`" in page
        assert f"/tinyarch-lab/docs/charts/isoflop-results-{language}.svg" in page
        for row in bench["isoflop"]["results"]:
            assert f"#results?run={row['preset']}" in page
        zoo = generator.zoo_page(atlas, zh=zh)
        assert "[arXiv:arXiv:" not in zoo
        for row in atlas["presets"]:
            assert f"#atlas?preset={row['name']}" in zoo
            assert f"`{row.get('tier') or 'study'}`" in zoo
            if row.get("arxiv_id"):
                raw_id = str(row["arxiv_id"]).removeprefix("arXiv:").strip()
                assert f"[arXiv:{raw_id}](https://arxiv.org/abs/{raw_id})" in zoo


def test_zoo_page_strips_arxiv_prefix_and_renders_tier():
    atlas = {
        "presets": [
            {
                "name": "demo_preset",
                "family": "baseline",
                "tier": "flagship",
                "title": "Demo Preset",
                "tagline": "Short demo.",
                "arxiv_id": "arXiv:2501.00001",
                "config_summary": {
                    "mixer": "gqa",
                    "pe": "rope",
                    "residual": "prenorm",
                    "ffn": "swiglu",
                    "loop_mode": "none",
                },
            }
        ]
    }
    for zh in (False, True):
        page = generator.zoo_page(atlas, zh=zh)
        assert "`flagship`" in page
        assert "[arXiv:2501.00001](https://arxiv.org/abs/2501.00001)" in page
        assert "arXiv:arXiv:" not in page


def test_ablations_and_labs_follow_exported_membership(exports):
    bench, _ = exports
    suites = bench["ablations"]["suites"]
    labs = bench["conjectures"]["labs"]
    labs = labs.values() if isinstance(labs, dict) else labs
    lab_ids = [lab["id"] for lab in labs]
    for zh in [False, True]:
        page = generator.ablations_page(bench, zh=zh)
        assert page.count("\n## ") == len(suites)
        for suite in suites.values():
            assert f"#ablations?suite={suite['suite']}" in page
            for row in suite["results"]:
                assert f"`{generator.clean_cell(row['arm'])}`" in page
                assert f"{row['val_bpb']:.4f}" in page
        page = generator.labs_page(bench, zh=zh)
        assert all(f"#ablations?lab={lab_id}" in page for lab_id in lab_ids)


def test_parity_detects_headings_and_exact_or_lower_bound_metadata(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    zh = docs / "zh-cn"
    zh.mkdir(parents=True)
    (docs / "sample.md").write_text("## First\n```text\n## Example\n```\n")
    (zh / "sample.md").write_text("## 第一节\n```text\n## 示例\n```\n")
    website = tmp_path / "website"
    website.mkdir()
    metadata = website / "index.html"
    metadata.write_text(
        '<title>244 Architectures, 28 Optimizers, 42 Labs</title><meta content="150+ architecture presets">'
    )
    data = {
        "research_atlas.json": {"presets": [{}] * 244, "optimizer_count": 28},
        "benchmark_data.json": {"conjectures": {"labs": [{}] * 42}, "ablations": {"suites": {}}},
    }
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(generator, "DOCS", docs)
    monkeypatch.setattr(generator, "load_json", data.__getitem__)
    assert generator.check_parity() == []
    (zh / "sample.md").write_text("No section yet\n")
    metadata.write_text("<title>245 Architectures, 29 Optimizers, 43 Labs</title>")
    errors = generator.check_parity()
    assert any("Heading parity" in error for error in errors)
    assert any("Code-block parity" in error for error in errors)
    assert sum("metadata count mismatch" in error for error in errors) == 3
    metadata.write_text("<title>245+ Architectures</title>")
    assert any("metadata count mismatch" in error for error in generator.check_parity())
    (docs / "sample.md").write_text("## First\n| A | B |\n|---|---|\n| 1 | 2 |\n")
    (zh / "sample.md").write_text("## 第一节\n")
    metadata.write_text("<title>244 Architectures</title>")
    assert any("Table parity" in error for error in generator.check_parity())
    (zh / "sample.md").write_text("## 第一节\n| 甲 | 乙 |\n|---|---|\n| 1 | 2 |\n")
    (docs / "sample.md").write_text("## First\n[Bad](/tinyarch-lab/#not_a_tab?foo=1)\n")
    link_errors = generator.check_parity()
    assert any("#not_a_tab" in error for error in link_errors)
