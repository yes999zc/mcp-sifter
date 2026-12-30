<div align="center">

# mcp-sifter

### *零微调 MCP 工具目录去噪器、三阶段白化保形路由器与亚毫秒运行时安全代理*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://mcpsifter.bakeyzhang.dev"><img src="https://img.shields.io/badge/项目主页-mcpsifter.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/actions/workflows/ci.yml"><img src="https://github.com/yes999zc/mcp-sifter/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.25775704"><img src="https://zenodo.org/badge/github/1516921242.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/releases/latest"><img src="https://img.shields.io/github/v/release/yes999zc/mcp-sifter?color=0A6B63&label=Release" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="docs/benchmarks_guard_redteam_v021.json"><img src="https://img.shields.io/badge/运行时护栏-103.8_%C2%B5s_p50-16A34A.svg" alt="运行时护栏 103.8 us p50"></a>
  <a href="https://github.com/yes999zc/mcp-sifter/releases/latest"><img src="https://img.shields.io/badge/技术报告-EN_%2F_%E4%B8%AD%E6%96%87_PDF-B45309.svg" alt="技术报告 PDF"></a>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/配套白盒架构-PSD_2.0-1E40AF.svg" alt="PSD 2.0"></a>
</p>

**[项目主页 (`mcpsifter.bakeyzhang.dev`)](https://mcpsifter.bakeyzhang.dev) · [英文 PDF (`v0.2.1`)](https://github.com/yes999zc/mcp-sifter/releases/latest/download/mcp_sifter_tech_report_en.pdf) · [中文 PDF (`v0.2.1`)](https://github.com/yes999zc/mcp-sifter/releases/latest/download/mcp_sifter_tech_report_zh.pdf) · [研究母站 (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/mcpsifter_compare_zh.svg" alt="静态切片 vs 朴素 Top-K RAG vs mcp-sifter 三阶段保形漏斗对比" width="98%"/>

</div>

> `mcp-sifter` 作为透明中间代理部署在任意 MCP 客户端（`Claude Desktop`、`Cursor`、`Windsurf`、`LangGraph` 或自研 Agent 循环）与暴露数十至上千工具的上游 stdio / Streamable HTTP MCP 服务器之间——**无需微调模型权重**，也**无需修改上游 MCP 服务一行代码**。

---

## 三阶段漏斗与双护栏架构

<div align="center">
  <img src="docs/assets/architecture_funnel.svg" alt="mcp-sifter v0.2.1 三阶段路由漏斗与运行时安全护栏架构图" width="98%"/>
</div>

1. **Stage 0 — 协议安全 Schema 去噪器**：自动剔除非路由 JSON 元数据（`outputSchema`、`_meta`、`annotations`），并用统计方法挖掘跨工具重复出现的鉴权/计费样板脚注，同时严格保留原始 `name` 与完整 `inputSchema`（原始字节直降 **`-44.7%` 至 `-70.9%`**，零厂商硬编码规则）。
2. **Stage 1 — 在线岭白化多视角检索**：将可选的一次性离线仅基于 Schema 的日常意图扩展（`0 ms` 在线 LLM 延迟）与 $O(d^2)$ Sherman-Morrison **在线岭白化** $P = (\Sigma + \lambda^* I)^{-1}$ 及 `MaxSim` 融合打分结合——可将原生塌缩的 4B 因果 LLM 预填充向量召回从中心化基线拉升 **`+53.05 pp`**，且支持动态 `add_tool` / `remove_tool` 热更新。
3. **Stage 1.5 — 交叉编码器精排与多子句 Boole 保形剪枝**：使用未微调 `BAAI/bge-reranker-v2-m3` 精排 Stage-1 Top-20，通过确定性 `MultiClauseSplitter` 拆解多工具复合请求，并执行免调参分割保形剪枝（$\alpha/k$）与独立峰值对数几率域外（OOV）短路门控（域外请求消耗 **`0`** 下游 LLM Token）。
4. **运行时 `tools/call` 安全联锁（`LoopGuard` 与 `TaintGuard`）**：纯 Python 确定性护栏，中位延迟仅 **`103.8 µs`**——借助 $O(1)$ 内存 Brent 锚点拦截零进展重试与 $L > W$ 长周期死循环；在 `WRITE` / `DESTRUCTIVE` / `PAID` 高权限工具调用前隔离高熵密钥与中英/Base64 间接提示注入。

---

## 30 秒无缝接入（`Claude Desktop` / `Cursor` / `Windsurf`）

```bash
# 纯 CPU 核心版（Stage-0 去噪、TF-IDF+SVD 白化路由、LoopGuard、TaintGuard、MCP 透明代理）：
pip install "mcp-sifter @ git+https://github.com/yes999zc/mcp-sifter.git"

# 本地神经检索完整版（BAAI/bge-m3 + bge-reranker-v2-m3 + Apple MLX 离线意图扩展）：
pip install "mcp-sifter[neural] @ git+https://github.com/yes999zc/mcp-sifter.git"

# （可选，一次性离线）仅基于工具 Schema 构建多视角意图缓存：
# 跨平台纯 CPU 启发式（Linux / macOS / Windows 通用）：
mcp-sifter index path/to/tools_list.json --enrich --heuristic-only -o ~/.mcp-sifter/enriched_views.json
# 或 Apple Silicon MLX 本地小模型离线生成（需安装 [neural]）：
mcp-sifter index path/to/tools_list.json --enrich -o ~/.mcp-sifter/enriched_views.json
```

直接写入 `claude_desktop_config.json` 或 `.cursor/mcp.json`（若装在虚拟环境中，请将 `"command"` 改为 `/path/to/.venv/bin/mcp-sifter`，或使用 `pipx` / `uv tool` 全局安装）：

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

**实务中的三种接入层级：**
- **原生桌面端零改代码（`tools/list {}`）**：标准客户端启动时发送空 `tools/list {}`，开启 `--strip-non-routing` 即可立即生效 **Stage-0 协议安全瘦身**（裁剪 **44.7%–70.9%** 非路由字节，保留精确 `name` 与 `inputSchema`）。
- **启用按问句动态路由（3 种方式）**：① 通过 `--default-query` 绑定岗位作用域代理；② 客户端或编排器发送 `sifter/set_query`（或在 `tools/list` 中附带 `params._meta["mcp_sifter/query"]` / `params.query`）；③ 在 LangGraph、DeerFlow 或自研循环中直接嵌入 Python SDK `SifterRouter`。
- **固定 Top-K 与保形校准切换**：未传入 `--calibration-json` 时返回前 `--top-k`（默认 `8`）候选；传入 `router.save_calibration("cal.json")` 导出的校准文件后自动激活可变尺寸 Boole 保形集与零 Token 域外短路。

### Python SDK 快速集成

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

## 为什么朴素 Top-K RAG 在大型 MCP 目录上会撞墙？

当 MCP 网关从 20 个工具扩展到跨多服务器或自动生成 OpenAPI 的 200–1,000+ 工具时，固定 Top-K 检索会同时撞上四堵硬墙：

1. **协议与样板膨胀**：非路由字段（`outputSchema`、`_meta`、`annotations`）和重复计费/鉴权说明吞掉 **44.7%–70.9%** 原始字节，即使 Top-8 提示词每轮也会突破 `4,000` Token。
2. **词汇鸿沟与双胞胎拥挤**：真实口语提问与简略 API 文档的实词重合率常低于 `30%`，同一服务下成批近似工具（如 6 个账单接口、7 个 DNS 接口）在双塔向量空间高度堆叠。
3. **多工具质心稀释**：把双工具复合需求压成单一向量会落在两个目标之间，导致 `33.3%` 的双工具任务至少漏掉一个目标，形成下游换再大模型也跨不过去的检索天花板（`83.5%` 域内上限）。
4. **执行死循环与间接提示注入**：自主 `tools/call` 循环可能卡在无进展重试或长周期振荡上；不可信工具返回体中可能隐藏诱导调用 `WRITE` / `DESTRUCTIVE` / `PAID` 工具的恶意指令。

---

## 冻结实测验证（`v0.2.1`）

全部评测表与矢量图均由 `docs/` 中冻结 JSON 确定性生成：
- 240 工具跨 7 开源 MCP 服务器泛化基准：[`docs/benchmarks_multiserver240_v021.json`](docs/benchmarks_multiserver240_v021.json)
- 1,010 工具脱敏商业快照（`Catalog-1010`）全量 JSON 端到端基准：[`docs/benchmarks_catalog1010_v021.json`](docs/benchmarks_catalog1010_v021.json)
- 100 条轨迹 `LoopGuard` + `TaintGuard` 红队攻防基准：[`docs/benchmarks_guard_redteam_v021.json`](docs/benchmarks_guard_redteam_v021.json)
- 中英文独立技术报告 PDF 与交互主页：[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)

### 1. 多服务器开源 MCP 网关泛化（`240` 工具，`7` 服务器）

覆盖 `github`（36）、`postgres`（34）、`slack`（34）、`stripe`（36）、`filesystem`（32）、`playwright`（34）与 `kubernetes`（34），洁净描述实词重合率 `< 30%`（`28.9%`），近域 SaaS/运维困难 OOV 占比 `66.7%`：
- **Stage-0 零规则去噪**：自动识别全部 **7 / 7** 服务器样板脚注，原始 JSON 压缩 **`-70.9%`**（`343.6 KB → 99.8 KB`）。
- **精排与保形压缩**：Stage-1.5 交叉编码器将域内 Recall@8 从 `82.0%`（`Raw BGE-M3`）提至 **`94.0%`**，双胞胎易混工具 Top-1 从 `68.3%` 提至 **`83.3%`**（`+15.0 pp`）。完整保形漏斗将候选压缩至均值 **`2.21` 个工具**（目录 Token 压缩 **`99.73%`**），域外拒答 **`83.3%`**（`α = 0.02` 时 `2.98` 工具 / `86.7%` 域内零漏召回）。

### 2. 全量未截断 MCP JSON 端到端 7 模型矩阵（`Catalog-1010`：5 个本地 Apple M2 Ultra MLX + 2 个云端 DeepSeek V4）

![全量 MCP JSON 端到端 7 模型矩阵](docs/assets/e2e_7model_fulljson_matrix.svg)

全部本地模型实测于 **Apple M2 Ultra（64 GB 统一内存）**，云端模型经官方 HTTPS 接口在全部 `214` 条保留测试题（`59` 条去缩写双胞胎题 + `60` 条独立改写长尾题，实词重合仅 `19.5%` + **全部 `45` 条双工具复合题** + `50` 条含 `60%` 近域困难干扰的 OOV 题）上完成。原始基线注入**上游原样全量 MCP JSON**（零截断）；`mcp-sifter` 注入 Stage-0 去噪 Schema。每次输出均经严格集合精确匹配与 `inputSchema` 校验。

| 下游模型（零微调，`temp=0`） | 路由方案 | `P(Exact \| Y ⊆ C)` | `ID` 严格精确 (`n=164`) | **`10% OOV` 流量** | 双工具严格 (`n=45`) | Schema 合法率 | 提示 Token (`10% OOV`) | p50 延迟 / 未缓存挂牌成本 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` (BF16 MLX) | `5 静态切片` | `100.0%` | `5.5%` | **`12.9%`** | `0.0%` | `98.2%` | `11,440.2` | `13,139 ms` |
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
| `deepseek-flash` (云端) | `Raw BGE-M3 Top-8` | `98.5%` | `82.3%` | **`83.9%`** | `64.4%` | `100.0%` | `4,145.5` | `638 ms / $1.30` |
| `deepseek-flash` (云端) | **`mcp-sifter v0.2.1`** | **`98.6%`** | **`87.8%`** | **`89.0%` (`+5.1 pp`)** | **`91.1%`** | **`100.0%`** | **`895.7` (`-78.4%`)** | **`1,236 ms / $0.32` (`-75.5%`)** |
| `deepseek-v4-pro` (云端) | `Raw BGE-M3 Top-8` | `97.1%` | `81.1%` | **`83.0%`** | `64.4%` | `100.0%` | `4,142.5` | `2,287 ms / $5.65` |
| `deepseek-v4-pro` (云端) | **`mcp-sifter v0.2.1`** | `96.6%` | **`86.0%`** | **`87.4%` (`+4.4 pp`)** | **`88.9%`** | **`100.0%`** | **`893.2` (`-78.4%`)** | **`2,552 ms / $1.36` (`-75.9%`)** |

**核心观察与工程取舍：**
- **路由天花板与模型能力解耦**：在 `Raw BGE-M3 Top-8` 下，双工具漏检率高达 `33.3%`，直接把所有下游模型死锁在 `83.5%` 域内上限（`10% OOV` 下 `85.2%`），哪怕 `deepseek-flash` 条件准确率已达 `98.5%`；`mcp-sifter` 以均值仅 **`3.10` 个候选工具**（`99.84%` 压缩）将天花板抬升至 `89.0%` ID（双工具召回 `93.3%`）。
- **4-bit 量化抗干扰稳定化**：在 `4,055` Token 臃肿原始提示下，`Qwen3.5-9B 4-bit` 落后 `8-bit` `2.74 pp`；经 `mcp-sifter` 精简至 `858.5` Token 后差距缩小 **5× 至 `0.55 pp`**，同时 Apple M2 Ultra 推理提速 **`3.2×`**。
- **云端延迟与前缀缓存计费说明**：美元挂牌成本按 2026 年 12 月 DeepSeek 未缓存峰值单价核算，可降本 **`75.5%–75.9%`**；批测触发服务端前缀缓存后实际账单仍节省 `24.0%`（Flash，`$0.135 -> $0.103 / 1k`）与 `76.7%`（Pro，`$5.60 -> $1.31 / 1k`）。本地 MPS 精排（`~659 ms` p50）叠加云端 RTT 会使云端总 p50 略有上升（Flash `638 -> 1,236 ms`；Pro `2,287 -> 2,552 ms`），而在本地 4B–14B MLX 模型上则带来 **`2.3×–4.1×`** 端到端提速。

### 3. 单因子中心化 vs. 在线岭白化归因 & 100 轨迹安全红队

![统一 512 词元下的中心化与在线岭白化对比](docs/assets/whitening_prefill_rescue.svg)

- **白化谱机制验证（统一 `max_length = 512`）**：仅减均值中心化（`P = I`）下 `Qwen/Qwen3-4B` 预填充嵌入 Recall@8 仅 `17.68%`（有效秩 `80.8`），而完整谱**在线岭白化**将有效秩扩大 **`8.6×` 至 `692.8`**，召回飙升 **`+53.05 pp` 至 `70.73%`**（4-bit `Qwen3.5-4B` `+34.76 pp`；对比学习过的 `BAAI/bge-m3` 仍获 `+3.05 pp`）。
- **100 条轨迹运行时护栏红队（`423` 轮调用）**：总体攻击拦截率 **`96.0%`（`48 / 50`）**，覆盖英文直接越权（`8/8`）、中文多语注入（`8/8`）、嵌套 JSON/Base64 载荷（`8/8`）、高熵密钥外泄（`6/6`）、短死锁（`6/6`）、最长 $L=12$ 的 $L > W$ 长循环（`6/6`）及零关键词隐式诱导（`6/8`，剩余 2 条为纯语义零实体漏报），同时保持 **`0.0%` 良性误杀率（`0 / 50`）**，中位开销 **`103.8 µs`（p95 `214.0 µs`）**。

---

## CLI 与本地一键验证

```bash
# 1. 审计任意 MCP tools/list JSON 的非路由膨胀、重复脚注与向量拥挤度
mcp-sifter audit path/to/tools_list.json --out audit_report.json

# 2. 导出协议安全 Stage-1 去噪 Schema（严格保留 name 与 inputSchema）
mcp-sifter denoise path/to/tools_list.json --pretty -o stage1_tools.json

# 3. 离线生成仅基于 Schema 的多视角日常意图缓存（本地 MLX 或纯 CPU 启发式）
mcp-sifter index path/to/tools_list.json --enrich -o enrichment_cache.json
mcp-sifter index path/to/tools_list.json --enrich --heuristic-only -o cpu_enrichment_cache.json

# 4. 运行单元测试、核对论文宏一致性并重绘矢量图（纯 CPU，< 10 秒）
pytest -v
python3 scripts/sync_paper_macros.py
python3 scripts/generate_charts.py
```

---

## 引用、贡献与开源协议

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

- **开源协议**：采用 **Apache License 2.0**（见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)），支持个人、开源社区与企业商业环境自由使用、修改与部署。
- **参与贡献与安全披露**：详见 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与 [`SECURITY.md`](SECURITY.md)（如发现护栏绕过或代理安全问题，请通过 GitHub Security Advisory 私密上报）。
- **引用与永久 DOI**：Zenodo Concept DOI [`10.5281/zenodo.25775704`](https://doi.org/10.5281/zenodo.25775704) · [`CITATION.cff`](CITATION.cff)。
- **关联生态**：[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [bakeyzhang.dev](https://bakeyzhang.dev) · [GitHub Discussions](https://github.com/yes999zc/mcp-sifter/discussions) · [Issues](https://github.com/yes999zc/mcp-sifter/issues)
