# Security Policy

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on this repository rather than opening a public issue containing sensitive details.

## Security Hygiene

- Model checkpoint deserialization uses `torch.load(..., map_location=..., weights_only=True)` to prevent arbitrary pickle execution.
- Notebook outputs and execution counts are stripped before commit and verified in CI (`.github/workflows/ci.yml`) to prevent accidental local path or data leakage.
- No credentials, API tokens, or raw datasets (`aclImdb/`, `*.pt`) are committed.
