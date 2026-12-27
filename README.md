# ocr-agent-contract · OCR Agent 合同文档智能处理助手

> 运行在本机的合同 PDF 智能处理桌面应用：**导入合同 → 解析/OCR → 合同分析/智能问答 → 原文证据定位与人工核对**。
>
> 技术栈：Python 3.11 · PySide6 · FastAPI + Uvicorn · SQLite（WAL + FTS5）· PyMuPDF / pypdfium2 · LangGraph · httpx · PyInstaller。
>
> 当前状态：**V1.0 实习成果版（功能开发到任务包 8）**。核心解析、检索、合同分析、Agent 问答、证据定位、模型配置中心与 Windows 打包均已实现，并有自动化测试与离屏打包验证；真实桌面人工验收、真实云端/本地大模型端到端仍未完全验证，详见 [已知局限](#已知局限与未验证项)。

## 当前已实现的能力

- **三进程桌面架构**：PySide6 工作台（GUI）通过 `QProcess` 启停本机 FastAPI（仅 `127.0.0.1`、每次启动随机令牌）与独立 Worker；SQLite（WAL）持久化任务与结果，重启可查。
- **PDF 导入与预览**：SHA-256 内容寻址、原件只读；`pypdfium2` 渲染、翻页/缩放/整页适配；支持在 PDF 中定位证据块。
- **解析与 Document IR**：
  - PyMuPDF 逐页分类：原生文字层直接提取，扫描页进入 OCR 路径（按页路由，混合型 PDF 支持）；
  - 解析引擎注册表 `parsing/ocr_registry.py`：内置本地 OCR（外部 PaddleOCR/Tesseract 子进程，可选）、DeepSeek-OCR 云端（逐页）、MinerU 云端（整本）；支持在配置中心添加任意多个 **OpenAI 兼容视觉 OCR 引擎**（`custom:<id>`，图片 → Markdown，无 grounding 坐标时如实降级为 `page_only`）；
  - 每次解析生成独立 `ParseRun` 与 `DocumentIR`（页/节点/表格/来源/坐标精度）；坐标经核实后才用于块级高亮，否则只跳页，不伪造定位；
  - 失败页/不可用 OCR 如实标记 `failed` / `ocr_pending`，不补写原文。
- **检索**：SQLite FTS5 中文全文检索，按文档 / ParseRun 隔离，支持检索结果跳页与定位。
- **合同分析**：`ClauseIndex` 候选召回 + 规则字段抽取 + 授权后大模型语义抽取（合同分析与问答共用「智能理解模型」配置），结果经程序校验后落库；结论绑定 Evidence（文档/ParseRun/节点/页码/引文），校验不通过会降级或剔除，不把不确定内容冒充为确定结论。
- **Agent 智能问答**：LangGraph `StateGraph` 的 `decide → execute` 工具调用循环；工具白名单、参数校验、调用次数/时间预算、连续失败熔断、取消与 `needs_human` 如实停止；回答附带可点击回到原文的证据。
- **模型配置中心**：本机 Ollama / 远程 Ollama / OpenAI 兼容云端接口；支持模型发现（只读，不下载）、连接测试、工具调用能力探测；`llm_providers.py` 以可注册的 Provider/Adapter 统一协议差异；API Key 存入 Windows 凭据管理器（非 Windows 开发环境回退到数据目录私有文件），不写入配置/日志/仓库。解析引擎配置持久化在数据目录的 `config/models.json`。
- **外发授权**：云端 OCR（DeepSeek/MinerU/自定义视觉引擎）与云端大模型调用前必须逐次授权；API 与 Worker 双重校验，默认拒绝，未授权不发起网络请求。
- **桌面工作台**：中央常驻 PDF 阅读区 + 右侧三视图（合同概览 / 智能问答 / 识别文本）+ 左侧导航 + 底部可展开详情抽屉；证据条目/识别文本整行可点击定位；跨文档切换按文档隔离；支持取消后台任务。
- **Windows 打包**：PyInstaller `onedir` 便携目录（`packaging/ocr_agent.spec` + `ocr_agent_launcher.py`）；打包版同一 exe 通过 `--serve-api` / `--run-worker` 派发 API/Worker，父进程看门狗回收子进程；开发/交付数据目录隔离。

## 目录结构

```text
ocr-agent-contract/
├─ src/ocr_agent/                 应用源码（包名 ocr_agent）
│  ├─ config.py                   路径/环境变量/预算/数据目录配置
│  ├─ db.py                       SQLite schema 与连接（WAL、FTS5）
│  ├─ model_config.py             模型配置中心（持久化、凭据引用、迁移）
│  ├─ llm_providers.py            LLM Provider/Adapter 抽象与注册
│  ├─ api/                        本机 FastAPI 服务与路由
│  ├─ worker/                     后台任务执行进程（解析/分析/问答/Agent）
│  ├─ parsing/                    页面分类、解析、Document IR、OCR 引擎注册表与云端适配
│  ├─ search/                     FTS5 中文检索
│  ├─ analysis/                   条款候选、规则抽取、LLM 语义抽取、证据校验与存储
│  ├─ agent/                      LangGraph Agent 循环、工具注册表、LLM 客户端
│  ├─ gui/                        桌面工作台、PDF 预览、模型设置、进程管理
│  └─ evaluation/                 OCR 质量评估（CER）
├─ tests/                         39 个测试模块 + 合成 PDF/真值/离线回放 fixture
├─ scripts/                       合成样本生成、基线/评测、GUI/打包验证脚本
├─ packaging/                     PyInstaller 配置与启动入口（构建产物不入库）
├─ docs/                         使用说明、架构图、阶段/任务包验收记录、总结报告
├─ OCR_Agent_工作台布局原型_PySide6风格.html   工作台布局原型（静态 HTML，仅供参考）
├─ pyproject.toml / uv.lock      依赖与锁定版本
├─ .env.example                  可选环境变量模板（仅变量名与占位符，不含密钥）
└─ README.md
```

### 数据流（简图）

```text
PDF ──哈希导入──> documents ──解析任务──> parse_runs + raw/ir.json (DocumentIR) + content_fts
                                              │
                                              ├─ 合同分析：ClauseIndex → 规则 +（授权）LLM → 校验 → findings/evidence
                                              ├─ Agent：LangGraph 决策循环 → 白名单工具 → 证据校验 → 回答
                                              └─ GUI：PDF 定位 / 证据高亮 / 导出 JSON、Markdown
```

## 安装与运行

### 环境要求

- Windows 10/11 x64（主要验证环境；其他平台未验证）
- Python 3.11 + [uv](https://docs.astral.sh/uv/)
- 无需 GPU；云端 OCR / 大模型与本地 PaddleOCR 均为可选能力，不配置也可使用原生 PDF 解析、规则分析等本地功能

### 启动

```bash
uv sync
uv run python -m ocr_agent.gui
```

- 桌面程序会自动拉起本机 API 与 Worker 子进程；关闭主窗口会回收后台进程。
- 数据目录：
  - 源码运行：`%LOCALAPPDATA%\ocr-agent-contract`
  - 打包运行（frozen）：`%LOCALAPPDATA%\OCR_Agent`
  - 可用环境变量 `OCR_AGENT_DATA_DIR` 覆盖（测试/自动化验证使用）。
- 模型与 API Key：在桌面「模型设置」中配置；Key 保存到 Windows 凭据管理器，不写入仓库或配置文件明文。也可以通过环境变量覆盖（变量名见 `.env.example`；**程序不会自动加载 `.env` 文件**，请在启动前设置到进程环境）。
- 本机 OCR（可选）：需要用户自备 PaddleOCR 环境或 Tesseract，并在模型设置中填写 Python/脚本/可执行文件路径；未安装时扫描页如实标记为未识别。

### 测试

```bash
uv run pytest -q
```

- 测试全部基于合成样本、离线回放（如 `tests/fixtures/deepseek_real_response_sample.json`）或 mock 凭据/模型，不依赖真实云端密钥；在无真实合同数据的情况下可运行。
- 测试范围包括：导入/API/Worker 子进程 e2e、解析与 OCR 回退、Document IR/坐标、FTS5、合同分析/语义抽取/证据校验、Agent 预算与熔断、取消竞态、离屏 GUI 流程、模型配置与 adapter 等。
- 少部分用例依赖本机 PaddleOCR/Tesseract 等外部环境，缺少时会跳过；GUI 并发用例在机器负载很高时可能出现时序型 flake，单独重跑可通过。

### 打包（可选）

打包配置位于 `packaging/ocr_agent.spec`（`onedir`，相对路径以 `packaging/` 为工作目录）。构建产物（`packaging/build/`、`packaging/dist/`、`packaging/verify_data/`）已被 `.gitignore` 排除，不入库。打包版不内置 PaddleOCR/Torch（本地 OCR 仍走外部脚本方案），云端 OCR 可用但需逐次授权。

## 文档索引

- [docs/使用说明.md](docs/使用说明.md)：面向使用者的安装、配置、处理合同与常见问题
- [docs/实习项目总结报告.md](docs/实习项目总结报告.md)：背景、架构、九大核心实现、成果与局限
- [docs/系统架构图.svg](docs/系统架构图.svg)：三进程协同、数据流与安全边界
- [docs/后续改进方向.md](docs/后续改进方向.md)：后续可做的实用性/准确性/效率/可靠性改进
- [docs/实习项目成果演示讲解稿.md](docs/实习项目成果演示讲解稿.md)：演示流程与讲解口径
- [docs/合同PDF清单.md](docs/合同PDF清单.md)：阶段 0 真实合同只读盘点（仅匿名统计，不含文件名/正文）
- `docs/任务包*`、`docs/阶段*`：各阶段开发与验收记录（部分含真实合同信息的记录已从版本库排除，仅本地保留）
- `docs/简历项目描述.md`：面向简历的项目概述

## 数据与安全边界

- **真实合同不入库**：`合同数据集/`、`demo/真实合同样例/`、`private/` 已被 `.gitignore` 排除；后者包含真实合同文件名映射，绝不提交。
- **解析/运行产物不入库**：`outputs/`、`data/`（含 Paddle 模型缓存）、`packaging/verify_data/`、`packaging/build/`、`packaging/dist/`、日志与数据库文件均在 `.gitignore` 中排除。
- **密钥不入库**：`.env`、`.env.*`（`.env.example` 模板除外）、`*.pem`、`*.key`、`secrets*`、`credentials*` 均排除；应用运行时不打印密钥、不将密钥写入配置文件/日志/数据库。
- **原件只读**：导入后按 SHA-256 保存副本，处理过程不改写原文件；解析结果与 raw 产物按 ParseRun 隔离留档。
- **本机通信**：API 只监听回环地址并校验启动时生成的随机令牌；令牌经子进程环境变量传递，不落盘。
- **云端外发控制**：OCR/LLM 云调用默认未授权；每次任务需明确同意，拒绝后只提供本地能力。
- **真实合同数据不入库**：项目开发中使用的真实合同 PDF、真实合同解析结果及私有文件名映射均不纳入本版本库；需要真实样本演示时由使用者在本机自行提供并遵守相应授权范围。

## 已知局限与未验证项

以下均依据现有代码与文档如实列出，不代表已通过验收：

1. 打包版与部分脚本的真实 Windows 桌面人工操作验收、真实云端/本地大模型端到端尚未完成（离屏渲染、脚本化决策和合成/离线回放不能替代真实环境验收）。
2. 人工核验（确认/更正/无法判断）的后端表与接口保留，但界面入口在历史版本中已移除；多文档比较（任务包 6）已取消，未实现。
3. 解析与表格还原能力取决于所选引擎：复杂表格、跨页合并单元格、扫描质量差的文档只能保留可信内容，规则抽取对偏门措辞覆盖有限；自定义视觉引擎不提供块级坐标，证据仅页级定位。
4. 打包版默认不含本地 PaddleOCR；离线识别扫描件需要用户另行配置 PaddleOCR/Tesseract 环境。
5. 本地 OCR 运行中取消只能在页间/子进程级别生效，不能硬中断正在进行的外部子进程；少量 GUI 自动化并发用例对机器负载敏感。

## 许可证与使用范围

本仓库目前未附带开源许可证；在取得项目归属方与合同数据提供方的明确授权前，请勿公开或向第三方分发。旧项目 `D:\Internship\ocr-agent` 保持独立，本项目未复制其业务源码（迁移审查见 `docs/旧模块复用审查报告.md`、`docs/待迁移模块清单.md`）。
