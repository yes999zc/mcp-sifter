# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch (`v0.2.x`).

## Reporting a Vulnerability or Guard Bypass

`mcp-sifter` includes deterministic runtime safety interlocks (`LoopGuard` and `TaintGuard`) and an MCP JSON-RPC proxy layer. If you discover:

- A bypass of `TaintGuard` taint tracking, encoding decoders, or privileged tool gating;
- A protocol parsing / JSON-RPC framing bug in `SifterMCPProxy`; or
- Any dependency or supply-chain security issue,

please **do not** open a public GitHub issue with working exploit payloads. Instead, report it privately via **GitHub Private Vulnerability Reporting (Security Advisories)** on this repository:

- https://github.com/yes999zc/mcp-sifter/security/advisories/new

Please include a minimal reproduction test case (sanitized of real secrets or private endpoints), affected `mcp-sifter` version, and expected vs. actual verdict.

## Security Scope & Honest Boundaries

`TaintGuard` and `LoopGuard` are **sub-millisecond (`~104 µs` p50) deterministic defense-in-depth interlocks** designed to sit in front of black-box MCP tools without adding an LLM judge call. As documented in the `v0.2.1` red-team benchmark (`96.0%` TPR / `0.0%` FPR across 100 trajectories):

- Purely semantic, zero-keyword, zero-entity social-engineering redirects (e.g., polite prose steering an agent to an unrelated `WRITE` tool without carrying tainted entities or override markers) remain outside structural taint tracking.
- Always pair `mcp-sifter` with least-privilege MCP server tokens, explicit `policy_overrides` for high-risk `WRITE` / `DESTRUCTIVE` / `PAID` tools, and human-in-the-loop confirmation (`ASK` verdicts) for irreversible actions.
