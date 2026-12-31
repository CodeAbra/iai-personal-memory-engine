# Security Policy

## Supported versions

The latest release receives fixes. Older releases are supported as listed below.

| Version | Supported |
|---------|-----------|
| 3.3.x   | Yes (latest) |
| 3.0 – 3.2 | No, update to 3.3 |
| 2.8.x   | Security fixes only |
| < 2.8   | No |

## Reporting an issue

Please do **not** open a public issue for defects that have security implications. This includes anything that could:

- Disclose stored memories to a third party.
- Allow recovery of stored data without the encryption key.
- Cause the daemon to execute arbitrary code from untrusted input.
- Bypass the local-only network posture.

### How to report

Use GitHub Security Advisories on the repository:

https://github.com/CodeAbra/iai-personal-memory-engine/security/advisories/new

Include:

- A description of the issue and its impact.
- Steps to reproduce, or a proof-of-concept if available.
- Affected version (`iai-mcp --version`).
- Your environment (operating system and version, Python version).

You will receive an acknowledgement within a reasonable window. There is no formal SLA; this is a single-maintainer project. Reports are handled on a best-effort basis.

## Disclosure

Once a fix is available, the advisory is published with credit to the reporter (unless anonymity is requested). Backports to older releases are not guaranteed.

## Threat model and scope

iai-mcp runs locally and is designed around the following assumptions:

- The host machine is trusted. An attacker with local code execution as the user can read the encryption key (`~/.iai-mcp/.crypto.key`) and the unlocked store.
- The MCP host (Claude Code, Claude Desktop, etc.) is trusted. Captured turns include whatever content the host sends.
- No network exposure. On macOS and Linux the daemon listens on a UNIX socket; on Windows it listens on a loopback port and checks a per-user token. The dashboard (`iai brain`) listens on `127.0.0.1`, only while it runs. Any change that listens beyond loopback or adds remote sync is out of scope and should be discussed in a public issue first.

### In scope for security reports

- Disclosure of the encrypted record text without the key.
- Weakening of the AES-256-GCM encryption-at-rest (key derivation, nonce reuse, etc.).
- Arbitrary code execution triggered by captured content.
- Path traversal or unsafe file operations under `~/.iai-mcp/`.
- Injection into the MCP wrapper that affects the host process.

### Out of scope

- Social engineering of the user.
- Physical access to an unlocked machine.
- Defects requiring the user to manually set insecure file permissions on `~/.iai-mcp/.crypto.key`.
- Denial-of-service against a single user's local daemon by their own process (the daemon is single-user by design).

## Cryptographic notes

- The text of records in the store is encrypted at rest with AES-256-GCM via the `cryptography` library (pyca/cryptography). Working files next to the store are not: the [plugin README](plugin/README.md#privacy) names the main ones.
- The key is 32 random bytes in `~/.iai-mcp/.crypto.key` (mode 0600), written by `iai-mcp daemon install` or `iai-mcp crypto init`. Only while there is no key file, `IAI_MCP_CRYPTO_PASSPHRASE` is used instead: the key is then derived from it with PBKDF2-HMAC-SHA256 (600,000 iterations).
- `iai-mcp crypto migrate-to-file` moves a key that an older version kept in the OS keychain into that file.

Cryptographic primitives are intentionally not hand-rolled. If you spot a misuse of an existing primitive, please report via the advisory flow above.
