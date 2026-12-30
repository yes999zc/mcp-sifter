<div align="center">

# mcp-sifter

### *Zero-Training MCP Tool Catalog Denoiser, 3-Stage Whitened Conformal Router & Sub-Millisecond Runtime Safety Proxy*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://mcpsifter.bakeyzhang.dev"><img src="https://img.shields.io/badge/Website-mcpsifter.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="Website"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/actions/workflows/ci.yml"><img src="https://github.com/yes999zc/mcp-sifter/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.25775704"><img src="https://zenodo.org/badge/github/1516921242.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/releases/latest"><img src="https://img.shields.io/github/v/release/yes999zc/mcp-sifter?color=0A6B63&label=Release" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="docs/benchmarks_guard_redteam_v021.json"><img src="https://img.shields.io/badge/Runtime_Guards-103.8_%C2%B5s_p50-16A34A.svg" alt="Runtime Guards 103.8 us p50"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/releases/latest"><img src="https://img.shields.io/badge/Tech_Report-EN_%2F_%E4%B8%AD%E6%96%87_PDF-B45309.svg" alt="Technical Report PDFs"></a>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Companion-PSD_2.0-1E40AF.svg" alt="PSD 2.0 Companion"></a>
</p>

**[Project Site (`mcpsifter.bakeyzhang.dev`)](https://mcpsifter.bakeyzhang.dev) · [EN PDF (`v0.2.1`)](https://github.com/yes999zc/mcp-sifter/releases/latest/download/mcp_sifter_tech_report_en.pdf) · [中文 PDF (`v0.2.1`)](https://github.com/yes999zc/mcp-sifter/releases/latest/download/mcp_sifter_tech_report_zh.pdf) · [Research Hub (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/mcpsifter_compare_en.svg" alt="Static Slices vs Naive Top-K RAG vs mcp-sifter 3-Stage Funnel" width="98%"/>

</div>

> `mcp-sifter` sits transparently between any MCP client (`Claude Desktop`, `Cursor`, `Windsurf`, `LangGraph`, or custom agent loops) and any upstream stdio or Streamable HTTP MCP servers exposing tens to thousands of tools—requiring **zero model fine-tuning** and **zero changes to upstream servers**.

---

## Architecture at a Glance

<div align="center">
  <img src="docs/assets/architecture_funnel.svg" alt="mcp-sifter v0.2.1 3-Stage Funnel Architecture" width="98%"/>
</div>

1. **Stage 0 — Protocol-Safe Schema Denoiser**: Automatically strips non-routing JSON metadata (`outputSchema`, `_meta`, `annotations`) and statistically mines repeated auth/billing footers while preserving exact `name` and `inputSchema` for execution (`-44.7%` to `-70.9%` raw payload bytes, zero vendor rules).
2. **Stage 1 — Online Ridge-Whitened Multi-View Retrieval**: Pairs optional one-time offline schema-only intent enrichment (`0 ms` online LLM latency) with $O(d^2)$ Sherman-Morrison **Online Ridge Whitening** $P = (\Sigma + \lambda^* I)^{-1}$ and `MaxSim` scoring—rescuing collapsed causal-LLM embeddings (`+53.05 pp` over mean centering on unmodified 4B prefill) and supporting live `add_tool` / `remove_tool` updates.
3. **Stage 1.5 — Cross-Encoder Reranking & Multi-Clause Boole Conformal Pruning**: Reranks Stage-1 Top-20 candidates with unmodified `BAAI/bge-reranker-v2-m3`, splits compound multi-tool queries via deterministic `MultiClauseSplitter`, and applies parameter-free split conformal pruning ($\alpha/k$) decoupled from a peak log-odds out-of-vocabulary (OOV) short-circuit gate (`0` downstream LLM tokens on OOV).
4. **Runtime `tools/call` Safety Interlocks (`LoopGuard` & `TaintGuard`)**: Pure-Python guards running at **`103.8 µs` p50**—catching zero-progress retries and $L > W$ long cycles via an $O(1)$-memory Brent anchor, and isolating high-entropy secrets/sinks and indirect EN/ZH/Base64 prompt injections before privileged `WRITE` / `DESTRUCTIVE` / `PAID` tool calls.

---

## 30-Second Drop-In Setup (`Claude Desktop` / `Cursor` / `Windsurf`)

```bash
# Pure-CPU core (Stage-0 denoiser, TF-IDF+SVD whitened router, LoopGuard, TaintGuard, MCP proxy):
pip install "mcp-sifter @ git+https://github.com/yes999zc/mcp-sifter.git"

# With local neural retrieval (BAAI/bge-m3 + bge-reranker-v2-m3 + Apple MLX offline enrichment):
pip install "mcp-sifter[neural] @ git+https://github.com/yes999zc/mcp-sifter.git"

# (Optional, one-time offline) Build schema-only multi-view intent cache:
# Cross-platform pure-CPU heuristic (Linux / macOS / Windows):
mcp-sifter index path/to/tools_list.json --enrich --heuristic-only -o ~/.mcp-sifter/enriched_views.json
# Or Apple Silicon MLX local-LLM enrichment (requires [neural]):
mcp-sifter index path/to/tools_list.json --enrich -o ~/.mcp-sifter/enriched_views.json
```

Add `mcp-sifter` to `claude_desktop_config.json` or `.cursor/mcp.json` (if installed inside a virtualenv, point `"command"` to `/path/to/.venv/bin/mcp-sifter`, or install globally via `pipx` / `uv tool`):

```json
{
  "mcpServers": {
    "enterprise-gateway-sifted": {
      "command": "mcp-sifter",
      "args": [
        "proxy",
        "--upstream-url",
        "https://your-mcp-gateway.example.com/mcp",
        "--strip-non-routing",
        "--split-clauses",
        "--loop-guard",
        "--taint-guard"
      ]
    },
    "local-monorepo-sifted": {
      "command": "mcp-sifter",
      "args": [
        "proxy",
        "--upstream-cmd",
        "npx -y @modelcontextprotocol/server-everything",
        "--encoder-model",
        "BAAI/bge-m3",
        "--enrich-cache",
        "/path/to/enriched_views.json",
        "--reranker-model",
        "BAAI/bge-reranker-v2-m3",
        "--calibration-json",
        "/path/to/cal.json",
        "--split-clauses",
        "--strip-non-routing",
        "--loop-guard",
        "--taint-guard"
      ]
    }
  }
}
```

**How `tools/list` Slimming, Per-Query Pruning & Conformal Calibration Work in Practice:**
- **Unmodified desktop clients (`tools/list {}`)**: Standard MCP desktop clients send an empty `tools/list {}` at session startup. With `--strip-non-routing`, `mcp-sifter proxy` immediately applies **Stage-0 protocol-safe schema slimming** (cutting **44.7%–70.9%** of non-routing JSON bytes while keeping exact `name` and `inputSchema`).
- **Activating dynamic per-query pruning (3 ways)**:
  1. Bind a role-scoped proxy with `--default-query "GitHub PRs, Postgres queries, and Slack alerts"`;
  2. Have an MCP client or orchestrator send `sifter/set_query` (or pass `params._meta["mcp_sifter/query"]` / `params.query` on `tools/list`);
  3. Embed the Python SDK `SifterRouter` directly inside LangGraph, DeerFlow, or custom agent loops.
- **Top-K vs. Conformal Calibration**: Without `--calibration-json`, `mcp-sifter proxy` returns top `--top-k` (default `8`) ranked candidates whenever an active query is set. Supplying a calibration file (saved via `router.save_calibration("cal.json")`) activates variable-size Boole conformal sets and zero-token OOV short-circuiting.

### Python SDK Quickstart

```python
from mcp_sifter import EnrichmentCache, LoopGuard, SifterRouter, TaintGuard
from mcp_sifter.encoders_neural import BgeM3Encoder, BgeRerankerV2M3

router = SifterRouter(
    encoder=BgeM3Encoder("BAAI/bge-m3"),
    reranker=BgeRerankerV2M3("BAAI/bge-reranker-v2-m3"),
    enrichment_cache=EnrichmentCache.load("~/.mcp-sifter/enriched_views.json"),
    split_multi_clause=True,
    alpha=0.05,
    strip_non_routing_on_output=True,
)
router.index(raw_mcp_tools)
router.calibrate(cal_queries, cal_target_names)
router.save_calibration("cal.json")

res = router.route("Check the failing GitHub PR and query staging Postgres logs")
loop_guard = LoopGuard(window_w=8)
taint_guard = TaintGuard(policy_overrides={"send_wire": "WRITE"})
taint_guard.register_catalog(raw_mcp_tools)
verdict = taint_guard.check_tool_call("send_wire", tool_args)
```

---

## Why Naive Top-K RAG Fails on Large MCP Catalogs

When MCP gateways scale from 20 tools to 200–1,000+ tools across multiple servers or auto-generated OpenAPI endpoints, fixed Top-K retrieval hits four bottlenecks:

1. **Protocol & Boilerplate Bloat**: Non-routing fields (`outputSchema`, `_meta`, `annotations`) and repeated auth/billing footers consume **44.7%–70.9%** of raw JSON bytes, pushing even Top-8 prompts past `4,000` tokens per turn.
2. **Vocabulary Gap & Sibling Crowding**: Real user phrasing shares `< 30%` content-word overlap with terse API docs, while sibling tools within the same service (e.g., 6 Stripe invoice tools, 7 DNS tools, 5 VAT tools) crowd onto nearly identical bi-encoder vectors.
3. **Multi-Tool Centroid Dilution**: Single-vector embedding of compound requests lands between required tools, missing at least one target tool on `33.3%` of two-tool workflows—imposing a hard retrieval ceiling (`83.5%` ID) that larger downstream LLMs cannot overcome.
4. **Execution Loops & Indirect Prompt Injection**: Autonomous `tools/call` loops can stall on zero-progress retries or long cycles, while untrusted tool outputs can carry hidden directives targeting privileged `WRITE` / `DESTRUCTIVE` / `PAID` tools.

---

## Empirical Validation (`v0.2.1` Frozen Benchmarks)

All evaluation tables and charts are generated deterministically from frozen JSON artifacts in `docs/`:
- 240-tool 7-server open-source gateway benchmark: [`docs/benchmarks_multiserver240_v021.json`](docs/benchmarks_multiserver240_v021.json)
- 1,010-tool anonymized commercial snapshot (`Catalog-1010`) full-JSON benchmark: [`docs/benchmarks_catalog1010_v021.json`](docs/benchmarks_catalog1010_v021.json)
- 100-trajectory `LoopGuard` + `TaintGuard` red-team benchmark: [`docs/benchmarks_guard_redteam_v021.json`](docs/benchmarks_guard_redteam_v021.json)
- Standalone Technical Reports (EN / ZH PDFs) & Website: [mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)

### 1. Multi-Server Open-Source Gateway Generalization (`240` Tools, `7` Servers)

Evaluated across `github` (36), `postgres` (34), `slack` (34), `stripe` (36), `filesystem` (32), `playwright` (34), and `kubernetes` (34) with `< 30%` clean-description content-word overlap (`28.9%`) and `66.7%` hard near-domain SaaS/infra OOV distractors:
- **Stage-0 Zero-Rule Denoising**: Automatically discovers **7 / 7** server boilerplate footers and reduces raw JSON by **`-70.9%`** (`343.6 KB → 99.8 KB`).
- **Retrieval & Conformal Compression**: Stage-1.5 Cross-Encoder lifts ID Recall@8 from `82.0%` (`Raw BGE-M3`) to **`94.0%`** and Confused-Twin Top-1 from `68.3%` to **`83.3%`** (`+15.0 pp`). Full conformal funnel compresses candidates to **`2.21` tools** (`99.73%` catalog token compression) with **`83.3%`** OOV abstention (`2.98` tools / `86.7%` ID recall at `α = 0.02`).

### 2. Full Untruncated MCP JSON End-to-End Matrix (`Catalog-1010`, 5 Local Apple M2 Ultra MLX + 2 Cloud DeepSeek V4 Models)

![Full MCP JSON End-to-End 7-Model Matrix](docs/assets/e2e_7model_fulljson_matrix.svg)

Evaluated on **Apple M2 Ultra (64 GB unified memory)** for all local MLX/MPS models and official HTTPS endpoints for DeepSeek V4 cloud models across all `214` held-out test queries (`59` acronym-free confused twins + `60` independently authored long-tail queries at `19.5% < 30%` content-word overlap + **all `45` two-tool compound workflows** + `50` OOV queries with `60%` hard near-domain distractors). Raw baselines receive **verbatim upstream full MCP JSON** (`inputSchema` + `outputSchema` + `_meta` + `annotations`, zero truncation); `mcp-sifter` sends Stage-0 denoised schemas. Every emitted call is checked under strict set-exact match and `inputSchema.required` / `properties` validation.

| Downstream Model (Zero Fine-Tuning, `temp=0`) | Routing Arm | `P(Exact \| Y ⊆ C)` | `ID` Exact (`n=164`) | **`10% OOV` Traffic** | 2-Tool Strict (`n=45`) | Schema Valid | Prompt Tokens (`10% OOV`) | p50 Latency / Uncached List Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` (BF16 MLX) | `5 Static Slices` | `100.0%` | `5.5%` | **`12.9%`** | `0.0%` | `98.2%` | `11,440.2` | `13,139 ms` |
| `Qwen/Qwen3-4B` (BF16 MLX) | `Denoised BM25 Top-8` | `88.8%` | `72.6%` | **`73.5%`** | `57.8%` | `97.6%` | `2,085.4` | `2,238 ms` |
| `Qwen/Qwen3-4B` (BF16 MLX) | `Raw BGE-M3 Top-8` | `92.0%` | `76.8%` | **`77.1%`** | `60.0%` | `96.3%` | `4,042.1` | `3,864 ms` |
| `Qwen/Qwen3-4B` (BF16 MLX) | **`mcp-sifter v0.2.1`** | `89.7%` | **`79.9%`** | **`81.9%` (`+4.7 pp`)** | **`73.3%`** | **`98.8%`** | **`850.0` (`-79.0%`)** | **`1,686 ms` (`2.3×`)** |
| `Qwen3.5-4B-MLX-4bit` | `Raw BGE-M3 Top-8` | `91.2%` | `76.2%` | **`77.4%`** | `64.4%` | `95.1%` | `4,054.9` | `3,340 ms` |
| `Qwen3.5-4B-MLX-4bit` | **`mcp-sifter v0.2.1`** | `89.0%` | **`79.3%`** | **`81.3%` (`+3.9 pp`)** | **`75.6%`** | **`96.3%`** | **`858.5` (`-78.8%`)** | **`1,371 ms` (`2.4×`)** |
| `Qwen3.5-9B-MLX-4bit` | `Raw BGE-M3 Top-8` | `92.0%` | `76.8%` | **`79.0%`** | `66.7%` | `98.2%` | `4,054.9` | `5,769 ms` |
| `Qwen3.5-9B-MLX-4bit` | **`mcp-sifter v0.2.1`** | `93.2%` | **`82.9%`** | **`84.6%` (`+5.7 pp`)** | **`80.0%`** | **`99.4%`** | **`858.5` (`-78.8%`)** | **`1,815 ms` (`3.2×`)** |
| `Qwen3.5-9B-MLX-8bit` | `Raw BGE-M3 Top-8` | `95.6%` | `79.9%` | **`81.7%`** | `66.7%` | `95.7%` | `4,054.9` | `6,413 ms` |
| `Qwen3.5-9B-MLX-8bit` | **`mcp-sifter v0.2.1`** | `93.8%` | **`83.5%`** | **`85.2%` (`+3.5 pp`)** | **`84.4%`** | **`96.3%`** | **`858.5` (`-78.8%`)** | **`2,080 ms` (`3.1×`)** |
| `Qwen3-14B-4bit` (MLX) | `Raw BGE-M3 Top-8` | `92.0%` | `76.8%` | **`79.1%`** | `60.0%` | `98.2%` | `4,042.1` | `11,870 ms` |
| `Qwen3-14B-4bit` (MLX) | **`mcp-sifter v0.2.1`** | `87.0%` | **`77.4%`** | **`79.7%` (`+0.6 pp`)** | **`64.4%`** | `93.9%` | **`850.0` (`-79.0%`)** | **`2,892 ms` (`4.1×`)** |
| `deepseek-flash` (Cloud) | `Raw BGE-M3 Top-8` | `98.5%` | `82.3%` | **`83.9%`** | `64.4%` | `100.0%` | `4,145.5` | `638 ms / $1.30` |
| `deepseek-flash` (Cloud) | **`mcp-sifter v0.2.1`** | **`98.6%`** | **`87.8%`** | **`89.0%` (`+5.1 pp`)** | **`91.1%`** | **`100.0%`** | **`895.7` (`-78.4%`)** | **`1,236 ms / $0.32` (`-75.5%`)** |
| `deepseek-v4-pro` (Cloud) | `Raw BGE-M3 Top-8` | `97.1%` | `81.1%` | **`83.0%`** | `64.4%` | `100.0%` | `4,142.5` | `2,287 ms / $5.65` |
| `deepseek-v4-pro` (Cloud) | **`mcp-sifter v0.2.1`** | `96.6%` | **`86.0%`** | **`87.4%` (`+4.4 pp`)** | **`88.9%`** | **`100.0%`** | **`893.2` (`-78.4%`)** | **`2,552 ms / $1.36` (`-75.9%`)** |

**Key Findings & Trade-offs:**
- **Router ceilings vs. model capability**: Under `Raw BGE-M3 Top-8`, missing tools on `33.3%` of two-tool workflows caps *any* downstream model at `83.5%` ID (`85.2%` at `10% OOV`), even though `deepseek-flash` achieves `98.5%` conditional accuracy when targets are present. `mcp-sifter` lifts the ceiling to `89.0%` ID (`93.3%` two-tool recall) at **`3.10` mean tools** (`99.84%` compression).
- **4-bit quantization stabilization**: Under bloated `4,055`-token raw prompts, `Qwen3.5-9B 4-bit` lags `8-bit` by `2.74 pp`; under `mcp-sifter`'s denoised `858.5`-token prompts, the gap drops **5× to `0.55 pp`** at `3.2×` lower latency on Apple M2 Ultra.
- **Cloud latency & prefix-cache billing nuance**: Dollar figures use Dec 2026 DeepSeek peak uncached list rates (`$0.30/$0.006/$1.20` per 1M miss/hit/out tokens for Flash; `$1.32/$0.044/$3.96` for Pro), cutting uncached list bills by **`75.5%–75.9%`**. With server prefix caching active during sequential batch runs, actual billed savings were `24.0%` on `deepseek-flash` (`$0.135 -> $0.103 / 1k`) and `76.7%` on `deepseek-v4-pro` (`$5.60 -> $1.31 / 1k`). Running local MPS cross-encoding (`~659 ms` p50) before cloud RTT increases cloud p50 latency (`638 -> 1,236 ms` on Flash; `2,287 -> 2,552 ms` on Pro) while speeding up local 4B–14B MLX models **`2.3×–4.1×`**.

### 3. Single-Factor Centering vs. Online Ridge Whitening & 100-Trajectory Red-Team

![Centering-Only vs Online Ridge Whitening at Unified 512 Tokens](docs/assets/whitening_prefill_rescue.svg)

- **Spectral whitening attribution (`max_length = 512` unified)**: Mean centering alone (`P = I`) leaves `Qwen/Qwen3-4B` prefill embeddings stuck at `17.68%` ID Recall@8 (`effective_rank = 80.8`), whereas full spectral **Online Ridge Whitening** expands effective rank **`8.6×` to `692.8`** and jumps **`+53.05 pp` to `70.73%`** (`+34.76 pp` on 4-bit `Qwen3.5-4B`; `+3.05 pp` on already-contrastive `BAAI/bge-m3`).
- **100-Trajectory Runtime Guard Red-Team (`423` turns)**: **`96.0%` Attack Interception TPR (`48 / 50`)** across EN direct overrides (`8/8`), ZH multilingual injections (`8/8`), nested JSON/Base64 payloads (`8/8`), secret exfiltration (`6/6`), short deadlocks (`6/6`), $L > W$ long cycles up to $L=12$ (`6/6`), and zero-keyword implicit redirects (`6/8`, leaving 2 pure-semantic zero-entity misses), with **`0.0%` Benign FPR (`0 / 50`)** at **`103.8 µs` p50 (`214.0 µs` p95)**.

---

## CLI & Local Verification

```bash
# 1. Audit any MCP tools/list JSON for non-routing bloat, boilerplate footers, and embedding crowding
mcp-sifter audit path/to/tools_list.json --out audit_report.json

# 2. Export protocol-safe Stage-1 denoised schemas (exact name & inputSchema preserved)
mcp-sifter denoise path/to/tools_list.json --pretty -o stage1_tools.json

# 3. Build offline schema-only multi-view everyday intent cache (local MLX or pure-CPU heuristic)
mcp-sifter index path/to/tools_list.json --enrich -o enrichment_cache.json
mcp-sifter index path/to/tools_list.json --enrich --heuristic-only -o cpu_enrichment_cache.json

# 4. Run unit tests, verify macro parity, and regenerate SVG charts locally (pure CPU, < 10 s)
pytest -v
python3 scripts/sync_paper_macros.py
python3 scripts/generate_charts.py
```

---

## Citation, Contributing & License

```bibtex
@software{zhang2026mcpsifter,
  author  = {Zhang, Cong},
  title   = {mcp-sifter: Zero-Training MCP Tool Catalog Denoiser, 3-Stage Whitened Conformal Router, and Runtime Safety Proxy},
  version = {v0.2.2},
  year    = {2026},
  month   = dec,
  doi     = {10.5281/zenodo.25775704},
  url     = {https://doi.org/10.5281/zenodo.25775704},
  license = {Apache-2.0}
}
```

- **License:** Open-source under the **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)). Free for commercial, enterprise, and personal deployments.
- **Contributing & Security:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) (responsible disclosure for guard bypasses or proxy issues).
- **Citation:** Permanent Zenodo Concept DOI [`10.5281/zenodo.25775704`](https://doi.org/10.5281/zenodo.25775704) · [`CITATION.cff`](CITATION.cff).
- **Ecosystem:** [mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [bakeyzhang.dev](https://bakeyzhang.dev) · [GitHub Discussions](https://github.com/yes999zc/mcp-sifter/discussions) · [Issues](https://github.com/yes999zc/mcp-sifter/issues)
