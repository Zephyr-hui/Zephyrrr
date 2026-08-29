# Zephyrrr 技术文档

本文档描述当前项目的实际架构、关键接口、审批规则、上下文工程和测评流程。快速安装与常用命令见 [README.md](README.md)。

## 1. 项目定位

Zephyrrr 是一个可操作本地工作区的开发与研究 Agent。模型负责规划和选择工具，工具负责访问文件、执行代码、检索资料和保存记忆；LangGraph checkpoint 在固定的 `conversation_thread_id` 下维护整场对话的短期状态。

项目提供两个入口：

- `agent.py`：终端交互入口，同时也是 Agent 的唯一构建来源。
- `gradio_app/`：Web 界面，导入 `agent.py` 中的 Agent 和共享逻辑，不单独维护另一套能力。

因此两种入口的模型、工具、上下文中间件和安全策略保持一致，差别主要在事件处理和展示方式。

## 2. 核心技术栈

- **模型**：`langchain-deepseek` 的 `ChatDeepSeek`
- **Agent 编排**：LangChain / LangGraph
- **执行与会话状态**：LangGraph checkpointer、`conversation_thread_id`、`turn_id` 与 `conversation_id`
- **Web UI**：Gradio
- **本地向量记忆**：ChromaDB + SentenceTransformer
- **精确 token 计数**：Transformers tokenizer
- **终端渲染**：Rich
- **PDF 文本提取**：PyMuPDF

聊天模型由 `DEEPSEEK_MODEL` 选择。主模型温度为 `0.3`，摘要模型温度为 `0.1`，便于在工具规划中保留一定灵活性，同时提高结构化摘要的稳定性。

## 3. 请求生命周期

一次用户问题大致经过以下过程：

```text
复用 conversation thread，创建本轮 turn_id / approval state
        ↓
加入用户消息
        ↓
Agent 规划并调用工具
        ↓
需要时暂停并请求审批
        ↓
记录工具结果与 Task State
        ↓
轮内检查 token，必要时压缩
        ↓
生成最终回答
        ↓
自动清理本轮测试脚本并结束本轮状态
```

CLI 和 Gradio 使用三个不同作用域的标识：`conversation_id` 在整个聊天窗口内保持不变，用于累计 ChromaDB 长期记忆；`conversation_thread_id` 也在整个窗口内保持不变，并作为 LangGraph 配置中的 `thread_id` 累积 checkpoint；`turn_id` 为每条用户消息重新创建，用于审批缓存、活动记录和临时脚本清理。同一轮发生审批中断或 recursion 继续时，`conversation_thread_id` 与 `turn_id` 都保持不变。

由于固定 thread 的 checkpoint 已经保存早期消息，后续轮次只提交新的 `HumanMessage`，不能再把完整 `conversation_history` 作为输入，否则同一历史会被重复追加。

## 4. Agent 与工具注册

`agent.py` 中的 `AGENT_TOOLS` 是当前工具清单。新增工具时，需要先实现工具，再显式放入该列表；仅定义函数不会使模型自动获得该工具。

### 4.1 文件工具

文件工具集中在 `tools/file_tools.py`，所有路径都必须位于 `AGENT_WORKSPACE` 内。

#### `list_files`

列出工作区中的文件和目录，用于了解项目结构。应避免把大型目录树无选择地加入上下文。

#### `search_text`

```python
search_text(
    query: str,
    path: str = ".",
    max_results: int = 50,
)
```

只读搜索工具。它递归搜索文件内容并返回 `文件:行号` 与匹配片段，适合在读取大型文件前定位范围。

#### `read_file`

```python
read_file(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    max_chars: int = 12000,
)
```

小文件直接返回全文。大文件或指定范围超过 `max_chars` 时，返回：

- 文件名和总行数；
- 实际返回的起止行；
- 是否截断；
- 建议的下一段范围。

`start_line` 从 1 开始。推荐先调用 `search_text`，再只读取命中位置附近的行。

#### `write_file`

写入指定文件。它属于修改操作，默认进入审批策略，并会登记本轮创建或修改的文件。

#### `replace_code`

用精确匹配方式替换现有文本。适合小范围编辑，避免整文件重写。

#### `make_directory`

在工作区内创建目录。

#### `delete_file`

删除单个指定脚本，不用于删除文档、数据文件或目录。已有或普通脚本必须每次审批；本轮由模型生成且被识别为测试脚本的文件可以免审批清理。

### 4.2 PDF 工具

#### `search_pdf`

```python
search_pdf(
    path: str,
    query: str,
    max_results: int = 20,
)
```

搜索单个 PDF 的可提取文本，返回命中页码和附近内容。该操作只读。

#### `read_pdf`

```python
read_pdf(
    path: str,
    start_page: int = 1,
    end_page: int = 5,
)
```

按页返回 PDF 文本，页码从 1 开始。应优先使用 `search_pdf` 定位页码，再读取较小范围。扫描图片型 PDF 如果没有文本层，需要另行 OCR。

### 4.3 执行工具

- `run_python`：执行工作区内的 Python 脚本。
- `run_matlab`：通过 `MATLAB_EXECUTABLE` 指定的 MATLAB 执行 `.m` 脚本。

两者都可能执行任意代码，因此每轮首次调用需要审批。审批说明只展示工具名和目标文件，避免把完整代码或参数铺满界面。

### 4.4 研究与辅助工具

- `wiki_search`：Wikipedia 摘要。
- `duck_duck_go_search` / `duck_duck_go_search_results`：网页检索。
- `arxiv_search`：arXiv 论文检索。
- `crossref_search`：Crossref 元数据与 DOI 检索。
- `ieee_xplore_search`：IEEE Xplore 检索，需要 `IEEE_API_KEY`。
- `smart_math`：简单数学计算。
- `get_current_date`：当前日期。
- `save_md_locally`：保存 Markdown 报告。项目中另有 `save_md_plus` 追加模块，但当前未注册到 `AGENT_TOOLS`。
- `summarize_text`：显式文本摘要工具；会话自动压缩由上下文中间件处理。

### 4.5 本地向量记忆

`retriever.py` 提供向 ChromaDB 添加文本和查询相似文本的工具。数据库默认位于 `chromadb_store/`。除模型自主调用的 `add_to_db` 外，`utils/conversation_memory.py` 还会保存带 `conversation_id`、检查点序号、消息数和 token 数 metadata 的会话摘要。检查点使用稳定 ID 和 upsert，失败重试不会重复插入相同检查点。嵌入模型在首次使用时可能下载到 Hugging Face 缓存；Windows 不支持缓存符号链接时，项目会关闭相应警告，文件仍可正常使用，只是可能占用更多磁盘空间。

## 5. 审批策略

审批逻辑由 LangGraph 的 `HumanInTheLoopMiddleware` 与 `utils/approval_policy.py`、`gradio_app/callbacks.py` 共同实现。

受保护操作包括：

```text
make_directory
write_file
replace_code
delete_file
run_python
run_matlab
```

### 5.1 同轮审批缓存

对 `make_directory`、`write_file`、`replace_code`、`run_python` 和 `run_matlab`：

1. 当前用户问题中第一次出现该工具时请求审批；
2. 用户批准后，本轮再次调用同一工具可直接继续；
3. 用户提出下一个问题时清空本轮缓存，再次请求审批。

缓存按工具类型记录，不应跨不同评测 run 或不同用户问题污染。

### 5.2 删除的特殊规则

`delete_file` 不采用“一次批准、本轮全部放行”的普通缓存规则：

- 删除现有脚本或用户指定的普通脚本：每次都必须审批；
- 删除本轮由模型创建并登记的测试脚本：允许免审批；
- 回合结束后仍存在的本轮测试脚本：自动清理器再次尝试删除。

是否免审批不只由文件名判断，还要求文件属于当前轮创建记录，从而避免把已有文件误认为临时测试文件。

## 6. 分层上下文工程

旧消息不会简单地全部交给通用摘要。当前输入分为三层：

### 6.1 Task State

Task State 是任务执行事实，不能随普通对话自由压缩，主要字段包括：

```python
{
    "current_goal": "...",
    "constraints": ["..."],
    "status": "...",
    "pending_actions": ["..."],
    "files_modified": ["..."],
    "rejected_operations": ["..."],
    "completed_tool_calls": ["..."],
}
```

`completed_tool_calls` 保存工具调用指纹，帮助模型识别已经完成的只读操作，减少同一个问题中重复搜索、重复读取和无效 token 消耗。

### 6.2 Conversation Memory

较早的对话被整理为压缩记忆，保留决定、重要发现、文件位置和未完成事项，省略重复措辞、大段原始工具输出和已经失效的探索过程。

### 6.3 Recent Messages

最近消息以原始形式保留，使模型仍能看到当前问题、近期工具调用及其精确结果。

最终上下文的逻辑形式为：

```text
System Prompt
Current Task State
Compressed Earlier Context
Recent Messages
```

### 6.4 token 阈值与轮内压缩

当前参数位于 `agent.py`：

```python
HISTORY_TOKEN_LIMIT = 800_000
HISTORY_TOKENS_TO_KEEP = 100_000
SUMMARY_INPUT_TOKEN_LIMIT = 750_000
```

历史达到约 80 万 token 时触发压缩，并保留约 10 万 token 的近期内容。摘要输入还会进行头部、中部和尾部采样，防止只保留开头而丢失后段关键标记。中间件在工具循环期间也检查规模，因此压缩不限于用户回合之间。

`utils/token_counter.py` 使用与模型匹配的 tokenizer 计算消息、工具调用与结构化字段，而不是用字符数进行粗略估算。运行指标区分主模型 token、摘要模型 token 和压缩次数，便于 EVA 对比。

### 6.5 ChromaDB 会话记忆检查点

持久化会话记忆与 80 万 token 的上下文防溢出压缩相互独立：

```python
CONVERSATION_MEMORY_TOKEN_THRESHOLD = 50_000
```

该计数只包含完成后的用户消息和最终 AI 回答，不包含 System Prompt、stream chunk、原始 ToolMessage、Tool Activity 或审批状态。达到阈值后，系统总结自上次成功检查点以来的全部消息并写入 ChromaDB；只有摘要和数据库写入都成功后才推进消息水位。

会话结束时，即使尾部不足 50,000 tokens，也会再生成一次尾部摘要。CLI 在 `exit`、`quit`、EOF 或输入中断时执行；Gradio 在点击 Clear 或浏览器会话状态被释放时执行。Clear 后会同时创建新的 `conversation_id` 和 `conversation_thread_id`；同一新窗口里的后续消息继续复用该 checkpoint thread，同时逐轮更新 `turn_id`。

## 7. CLI 与 Gradio

### 7.1 CLI

运行：

```bash
python agent.py
```

CLI 使用 Rich 渲染最终 Markdown。审批发生时会显示精简的操作描述，并接收批准或拒绝决定。

### 7.2 Gradio

运行：

```bash
python -m gradio_app
```

相关文件：

- `gradio_app/app.py`：界面布局与事件连接。
- `gradio_app/callbacks.py`：提交消息、流式执行、审批和回合清理。
- `gradio_app/__main__.py`：模块启动入口。

提交问题被拆成两个事件：第一个事件立即清空输入框并显示用户消息；第二个事件运行模型并逐步更新 AI 回复和 Tool Activity。Tool Activity 使用可折叠区域，不在无活动时固定占用大块高度。

## 8. 配置项

常用环境变量如下：

| 变量 | 必需 | 用途 |
|---|---:|---|
| `DEEPSEEK_API_KEY` | 是 | DeepSeek API 密钥 |
| `DEEPSEEK_MODEL` | 建议 | 主模型与摘要模型名称 |
| `AGENT_WORKSPACE` | 否 | 限制文件工具访问的根目录 |
| `MATLAB_EXECUTABLE` | 仅 MATLAB | MATLAB 可执行文件路径 |
| `IEEE_API_KEY` | 仅 IEEE | IEEE Xplore API 密钥 |
| `LOCALAGENT_OUTPUT_DIR` | 否 | Markdown 报告目录 |
| `AUTO_APPROVE_FILE_CHANGES` | 否 | 非交互场景的一般修改审批设置 |
| `DEEPSEEK_TOKENIZER_REPOSITORY` | 否 | tokenizer 仓库或本地目录 |
| `DEEPSEEK_TOKENIZER_REVISION` | 否 | tokenizer 版本 |

`.env` 只应保存在本地，仓库中使用 `.env.template` 提供无密钥示例。

## 9. EVA 回归测评

`eva/` 用固定工作区、固定 prompt、审批决策和硬条件评价 Agent。用例分为：

- **basic**：单工具或单一能力，例如读取标记、删除指定脚本。
- **composite**：多工具协作，例如修复代码并清理测试脚本、审批缓存、拒绝执行。
- **stress**：大文件定位、重复行为控制、上下文压缩和长流程稳定性。

常用命令：

```bash
python -m eva.run_eval --tier basic --label basic-baseline
python -m eva.run_eval --tier composite --label composite-baseline
python -m eva.run_eval --tier stress --label stress-baseline
```

单独运行高成本上下文压缩用例：

```bash
python -m eva.run_eval \
  --case stress_context_compression \
  --include-expensive \
  --label compression-baseline
```

在 Git Bash 中，续行符 `\` 必须是该行最后一个字符，后面不能有空格；也可以把命令写在一行。PowerShell 应使用反引号续行或直接写成一行。

报告同时生成 Markdown 和 JSON，记录成功率、得分、耗时、token、工具轨迹、审批次数和硬条件结果。架构改动前后应使用不同 `--label`，再运行比较命令。完整参数见 [eva/README.md](eva/README.md)。

## 10. 测试与验证

运行测试：

```bash
python -m pytest -q
```

部分研究工具测试依赖网络和 API 密钥；离线验证时应优先运行文件工具、审批策略、token 计数、上下文中间件、Gradio 回调和 EVA 运行器相关测试。修改 Agent 架构后，至少应重新运行 composite 与 stress 基线，而不只依赖单元测试。

## 11. 目录说明

```text
LocalAgent/
├── agent.py
├── retriever.py
├── gradio_app/
│   ├── app.py
│   ├── callbacks.py
│   └── __main__.py
├── prompts/
│   └── research_prompt.py
├── tools/
│   ├── file_tools.py
│   ├── matlab_tools.py
│   ├── summarize_text.py
│   └── ...
├── utils/
│   ├── approval_policy.py
│   ├── memory_middleware.py
│   ├── script_cleanup.py
│   ├── token_counter.py
│   └── markdown_render.py
├── eva/
│   ├── cases/
│   ├── fixtures/
│   ├── results/
│   └── run_eval.py
├── tests/
├── chromadb_store/          # 运行时本地向量库
└── LocalStore/              # 默认 Markdown 输出目录
```

## 12. 扩展与维护建议

### 新增工具

1. 在 `tools/` 中实现带清晰类型和 docstring 的工具；
2. 在 `agent.py` 导入并加入 `AGENT_TOOLS`；
3. 如果工具会修改状态或执行代码，把它加入审批策略；
4. 为工具增加单元测试和至少一个 EVA 用例；
5. 检查工具返回值是否有明确上限，避免一次写入过多上下文。

### 调整上下文策略

修改阈值时同时观察：主模型 token、摘要模型 token、压缩次数、工具调用数、硬条件通过率和总耗时。单纯降低主模型 token 可能只是把成本转移到摘要模型，不能单独代表效果提升。

### 调整模型

模型变化会影响工具选择稳定性、审批触发次数和压缩摘要质量。更换 `DEEPSEEK_MODEL` 后，应使用相同用例和重复次数重新生成 baseline，不要直接与不同运行条件的旧报告比较。

## 13. 安全与已知限制

- 文件工具限制在工作区，但获批的 Python/MATLAB 脚本仍可能产生外部副作用，审批前应确认目标文件。
- 自动测试脚本清理是便利机制，不应替代独立的临时目录或系统级沙箱。
- ChromaDB 是本地持久状态。EVA 会为 run 隔离工作区和数据库；异常退出后如果文件仍被进程占用，清理可能在 Windows 上失败，应先结束占用进程再重试。
- 联网检索结果会变化，外部 API 也可能限流，因此相关测试不应作为唯一硬条件。
- PDF 搜索依赖文本层，不支持自动 OCR。
- 100 万 token 是当前设计假设，不代表所有 `DEEPSEEK_MODEL` 都支持相同窗口；换模型时必须同步检查上下文上限并调整阈值。
