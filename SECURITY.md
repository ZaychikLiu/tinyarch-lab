# Security Policy

## Supported Versions

Security, determinism, and ledger-integrity fixes apply to actively supported release lines:

| Version | Supported | Notes |
| --- | --- | --- |
| `0.2.x` | Yes | Current public release line |
| `0.1.x` | Yes | Maintenance security fixes |
| `< 0.1.0` | No | Pre-release / internal snapshots unsupported |

## Scope

In-scope components include:

- `tinyarch_lab/gym/` container isolation, path mounting, and bearer-authenticated mutation endpoints
- `tinyarch_lab/runtime/checkpoint.py` and `tinyarch_lab/models/serialization.py` (`safetensors` / `weights_only=True` deserialization, SHA-256 verification, symlink & path-traversal defenses)
- `tinyarch_lab/checks/public.py` credential/secret sanitization and `tinyarch_lab/export_run.py` immutable evidence ledgers

## Reporting a Vulnerability or Integrity Bypass

Do **not** open a public issue for unpatched security, sandbox escape, or cryptographic receipt bypass vulnerabilities (including `tinyarch_lab/gym/` sandbox isolation, HMAC evidence signing, or audit checks).

Instead, please report confidentially via GitHub Security Advisories (<https://github.com/ZaychikLiu/tinyarch-lab/security/advisories/new>). Include minimal steps to reproduce on a fresh environment without leaking sensitive credentials or private cluster hostnames.

- Reports are acknowledged within **7 days**.
- Validated vulnerabilities receive coordinated remediation and a patched release before public disclosure.
- Third-party dependency advisories (`torch`, `numpy`, `safetensors`, Vite/React/Astro packages) follow upstream security coordination and automated Dependabot updates.
