# Zephyrrr

Zephyrrr 是一个面向本地工作区的开发与研究 Agent。它基于 LangChain/LangGraph 和 DeepSeek 模型，既可在命令行中运行，也提供 Gradio Web 界面；它能够检索和分段读取文件、修改代码、运行 Python/MATLAB、查询论文资料，并通过审批策略保护有风险的操作。

## 主要能力

- **工作区操作**：列出文件、文本检索、分段读取、写入、替换、建目录与删除文件。
- **大文件友好**：`read_file` 按行返回，`search_text` 先定位匹配位置，避免一次把大文件放进上下文。
- **PDF 检索**：`search_pdf` 返回命中页码，`read_pdf` 按页读取。
- **代码执行**：运行 Python 脚本；配置 MATLAB 后可运行 `.m` 文件。
- **研究工具**：Wikipedia、DuckDuckGo、arXiv、Crossref、IEEE Xplore、日期与数学工具。
- **本地记忆**：使用 SentenceTransformer 嵌入和 ChromaDB 保存、检索文本片段。
- **操作审批**：修改工作区和执行代码前请求确认，并支持同一问题内的审批缓存。
- **分层上下文**：将不可随意压缩的 Task State、可压缩的 Conversation Memory 和近期消息分开维护。
- **固定测评**：`eva/` 提供 basic、composite、stress 与 compression 用例，便于比较架构变化。

## 运行结构

```text
CLI (agent.py) ──────┐
                     ├─> LangGraph Agent ─> Tools / ChromaDB / Checkpoint
Gradio (gradio_app/) ┘          │
                                └─> approval + layered context
```

CLI 与 Gradio 使用同一个 Agent、工具集合、审批策略和上下文机制。Gradio 额外提供对话界面、可折叠 Tool Activity 和图形化审批控件。

## 安装

建议使用 Python 3.11 或更高版本。

```bash
python -m venv .venv
```

PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Git Bash：

```bash
source .venv/Scripts/activate
pip install -r requirements.txt
```

当前源码还直接使用 PyMuPDF；Gradio 入口需要 Gradio。如果这两个包尚未由环境提供，请补充安装：

```bash
pip install pymupdf gradio
```

## 配置

在项目根目录创建 `.env`。请勿提交真实密钥。

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_MODEL=your_deepseek_model

# Agent 可访问的工作区，默认是项目根目录
AGENT_WORKSPACE=C:/path/to/LocalAgent

# 可选：MATLAB 可执行文件
MATLAB_EXECUTABLE=C:/Program Files/MATLAB/R2026a/bin/matlab.exe

# 可选：IEEE Xplore
IEEE_API_KEY=your_ieee_api_key

# 可选：报告输出目录
LOCALAGENT_OUTPUT_DIR=C:/path/to/output

# 可选：自动批准一般文件修改；删除策略仍由专门规则控制
AUTO_APPROVE_FILE_CHANGES=false
```

精确 token 计数器默认使用 DeepSeek tokenizer。首次使用可能从 Hugging Face 下载 tokenizer，也可以把以下变量指向本地目录或指定版本：

```env
DEEPSEEK_TOKENIZER_REPOSITORY=deepseek-ai/DeepSeek-V4-Flash
DEEPSEEK_TOKENIZER_REVISION=refs/pr/16
```

## 启动

命令行：

```bash
python agent.py
```

Gradio：

```bash
python -m gradio_app
```

Gradio 默认显示本地访问地址。用户输入会先立即加入聊天记录，模型响应作为后续事件生成；工具活动栏可展开或折叠。

## 文件与 PDF 的推荐用法

不要直接完整读取未知大小的文件。先搜索，再读取相关范围：

```text
search_text(query="target", path="src")
→ src/foo.py:1837

read_file(
    path="src/foo.py",
    start_line=1800,
    end_line=1880,
)
```

PDF 同理：

```text
search_pdf(path="paper.pdf", query="FINAL_MARKER")
→ 命中第 27 页

read_pdf(path="paper.pdf", start_page=25, end_page=29)
```

文件较小时 `read_file` 返回全文；内容超过 `max_chars` 时会返回总行数、实际范围、截断状态和建议的下一段范围。

## 审批与测试脚本清理

以下操作受审批保护：

- `make_directory`
- `write_file`
- `replace_code`
- `delete_file`
- `run_python`
- `run_matlab`

在同一个用户问题中，一般受保护工具批准一次后可复用该批准；进入下一轮会重新建立审批状态。删除脚本采用更严格的策略：已有或普通脚本每次删除都要审批；仅本轮由模型创建并识别为测试用途的脚本可免审批删除，并会在回合结束时尝试自动清理。`delete_file` 不删除文档、数据文件或目录。

## 上下文工程

当前默认按约 100 万 token 上下文设计：历史达到 80 万 token 时触发压缩，保留约 10 万 token 的近期内容。压缩后的输入分为三层：

1. **Task State**：目标、约束、当前状态、待办、修改文件、被拒操作和已完成工具调用，不作为普通对话随意压缩。
2. **Conversation Memory**：较早对话的压缩记忆。
3. **Recent Messages**：最近的原始消息与工具结果。

轮内也会检查上下文规模，以降低长工具链在单轮中超限的风险。阈值与实现位于 `agent.py`、`utils/memory_middleware.py` 和 `utils/token_counter.py`。

运行状态分成三个作用域：`conversation_id` 在整个聊天窗口内保持不变并标识 ChromaDB 长期记忆；`conversation_thread_id` 同样在整个窗口内保持不变并作为 LangGraph checkpoint 的 `thread_id`；`turn_id` 则为每条用户消息重新生成，隔离审批缓存、Tool Activity 和临时脚本清理。每轮只向 checkpoint 追加新的用户消息，不再重复传入完整历史。系统只累计已完成的用户消息和最终 AI 回答；未保存内容达到 50,000 tokens 时生成摘要并写入 ChromaDB。点击 Gradio 的 Clear、关闭浏览器会话，或在 CLI 中退出时，不足阈值的尾部消息也会被总结保存。stream chunk、原始工具输出和审批日志不会进入这类长期记忆。

## EVA 测评

运行全部默认用例：

```bash
python -m eva.run_eval --label baseline
```

按层级运行：

```bash
python -m eva.run_eval --tier basic --label basic-baseline
python -m eva.run_eval --tier composite --label composite-baseline
python -m eva.run_eval --tier stress --label stress-baseline
```

compression 用例默认属于高成本测试，需要显式允许：

```bash
python -m eva.run_eval --case stress_context_compression --include-expensive --label compression-baseline
```

结果写入 `eva/results/`，临时工作区位于 `eva/.runs/`。完整的用例、评分和对比命令见 [eva/README.md](eva/README.md)。

## 项目结构

```text
LocalAgent/
├── agent.py                  # Agent 构建与 CLI 入口
├── gradio_app/               # Gradio UI 与事件回调
├── prompts/                  # 系统提示词
├── tools/                    # 文件、执行、检索、研究与报告工具
├── utils/                    # 审批、上下文、token 计数、清理与渲染
├── eva/                      # 固定用例、运行器与结果
├── tests/                    # 自动化测试
├── retriever.py              # ChromaDB 记忆工具
├── documentation.md          # 详细设计与维护说明
└── requirements.txt
```

## 数据与安全

- 工具只能访问 `AGENT_WORKSPACE` 内的路径，并会校验路径越界。
- ChromaDB 数据保存在本地 `chromadb_store/`。
- 报告默认写入 `LocalStore/`，可通过 `LOCALAGENT_OUTPUT_DIR` 修改。
- DeepSeek 与联网研究工具会把必要的请求内容发送给外部服务，请勿把密钥或敏感数据放入问题。
- `read_pdf` 依赖 PDF 的可提取文本；扫描版 PDF 目前不会自动 OCR。

更完整的架构、接口和维护说明请阅读 [documentation.md](documentation.md)。
