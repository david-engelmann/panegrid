# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security vulnerabilities privately using GitHub Security Advisories:
https://github.com/david-engelmann/panegrid/security/advisories/new

Do **not** open a public issue for undisclosed vulnerabilities. Include a minimal reproduction (such as a malformed Arrow IPC stream, oversized `PGVP` frame, or FFI boundary input) and expected vs. observed behavior.

We aim to acknowledge reports within 72 hours and provide a remediation plan or patch as quickly as possible.

## Key Security Boundaries

- **Arrow IPC Ingress:** Untrusted streams are validated against canonical schemas and overflow-checked during signed double-word rebasing.
- **`PGVP` v1 Protocol:** Incoming frames exceeding `4096` bytes or failing CRC32 verification are rejected before deserialization.
- **C FFI (`panegrid-ffi`):** Every `extern "C"` entrypoint validates null pointers and guards GPU operations behind active `AppLifecycleState`.
