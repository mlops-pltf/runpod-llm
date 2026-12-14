# Changelog

## 0.3.2 (2026-12-14)

- Installs on Intel Macs without Rust. `cryptography` 49+ and `bcrypt` 5.1+ ship no x86_64 macOS wheels, so on
  Intel Macs they are capped (`cryptography<49`, `bcrypt<5.1`) and `runpod` resolves to 1.10. Other platforms
  are unchanged.

## 0.3.1 (2026-12-14)

- Docs only: a "Before you start" section (RunPod account with credit, API key, Python 3.10+), the SSH sentence
  in Security fixed, and GitHub and PyPI links on every docs page.

## 0.3.0 (2026-12-14)

- First release on PyPI.
- Pods are created through RunPod's REST API v2; v1 (`rest.runpod.io`) was retired on 2026-11-15.
- `rpl`: a short alias for `runpod-llm`.
- `start` on a stopped pod whose host GPU is taken explains it and suggests `down` then `up`, instead of a
  `QueryError` traceback.
