PYTHON ?= python3
ENV := CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
FORMAT_TARGETS := tinyarch_lab tests scripts examples benchmarks docs/scripts/generate.py
MYPY_TARGETS := tinyarch_lab
PYTEST_XDIST_ARGS := $(shell $(PYTHON) -c "import importlib.util; print('-n auto --dist worksteal' if importlib.util.find_spec('xdist') else '')" 2>/dev/null)

.PHONY: lint format format-check typecheck build-check check-fast check-examples check-benchmarks check-pr check-ci check-site sync-docs doctor t0-evidence

lint:
	ruff check $(FORMAT_TARGETS)
	ruff format --check --exclude tinyarch_lab/backends/depth_attention_triton.py $(FORMAT_TARGETS)

format:
	ruff format --exclude tinyarch_lab/backends/depth_attention_triton.py $(FORMAT_TARGETS)

format-check:
	ruff format --check --exclude tinyarch_lab/backends/depth_attention_triton.py $(FORMAT_TARGETS)

typecheck:
	mypy $(MYPY_TARGETS)

build-check:
	rm -rf dist build
	$(PYTHON) -m build
	$(PYTHON) -m twine check --strict dist/*
	$(PYTHON) -m pip install --no-deps --force-reinstall dist/*.whl
	(cd /tmp && tinyarch-lab --version && tinyarch-lab check-public --root "$(CURDIR)" && tinyarch-lab doctor --determinism >/dev/null && $(PYTHON) -c "from tinyarch_lab.models.plugins import discover_plugins; p = discover_plugins(); assert len(p) >= 40, len(p); print(f'Wheel plugins OK: {len(p)}')")
	$(PYTHON) -m pip install --no-deps -e .

check-examples:
	@for s in examples/0[1-8]_*.py; do echo "Running $$s"; $(ENV) $(PYTHON) "$$s" >/dev/null || exit 1; done

check-benchmarks:
	$(ENV) $(PYTHON) benchmarks/bench_architectures.py --fast >/dev/null
	$(ENV) $(PYTHON) benchmarks/bench_context_scaling.py --fast >/dev/null
	$(ENV) $(PYTHON) benchmarks/bench_compile_parity.py --fast >/dev/null

check-fast:
	$(ENV) $(PYTHON) -m tinyarch_lab check-public
	$(ENV) $(PYTHON) -m tinyarch_lab plugins --audit
	$(ENV) $(PYTHON) -m tinyarch_lab doctor --preset dense_gqa
	$(ENV) $(PYTHON) -m tinyarch_lab doctor --determinism
	$(ENV) $(PYTHON) -m pytest -q tests/integration/test_runtime.py tests/integration/test_train_runtime.py tests/integration/test_serialization_and_interop.py tests/protocol/test_public_and_golden.py tests/cli/test_cli_and_mup.py tests/integration/test_wheel_and_cli_smoke.py tests/test_catalog_invariants.py

check-pr: lint typecheck check-examples check-benchmarks
	$(ENV) $(PYTHON) -m tinyarch_lab check-public
	$(ENV) $(PYTHON) -m tinyarch_lab plugins --audit --check-unknown-ops
	$(ENV) $(PYTHON) -m tinyarch_lab doctor --determinism
	$(ENV) $(PYTHON) -m tinyarch_lab export-run --check --integrity-only
	$(PYTHON) docs/scripts/generate.py --check
	$(ENV) $(PYTHON) -m pytest -q $(PYTEST_XDIST_ARGS) -m "not slow and not gpu"

check-ci: lint typecheck
	$(ENV) $(PYTHON) -m tinyarch_lab check-public
	$(ENV) $(PYTHON) -m tinyarch_lab plugins --audit --check-unknown-ops
	$(ENV) $(PYTHON) -m tinyarch_lab doctor --determinism
	$(ENV) $(PYTHON) -m tinyarch_lab export-run --check
	$(PYTHON) docs/scripts/generate.py --check
	$(ENV) $(PYTHON) -m pytest -q $(PYTEST_XDIST_ARGS) -m "not gpu"

check-site:
	npm test --prefix website
	npm run typecheck --prefix website
	npm run build --prefix website
	DOCS_BASE=/tinyarch-lab/docs/ OBSERVATORY_URL=/tinyarch-lab/ npm run build --prefix docs

sync-docs:
	$(PYTHON) docs/scripts/generate.py

doctor:
	$(ENV) $(PYTHON) -m tinyarch_lab doctor --all

t0-evidence:
	$(ENV) $(PYTHON) scripts/build_t0_evidence.py
