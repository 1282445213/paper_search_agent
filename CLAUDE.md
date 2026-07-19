# CLAUDE.md

## 项目概述

学术论文智能搜索 Agent（Academic Paper Search Agent）— 针对自然语言描述的复杂学术查询，自动化完成**查询理解 → 多维度检索 → 引文网络探索 → 论文排序 → 结构化输出**的全流程。

基于 MiroThinker 框架的 ReAct Agent 架构，复用了经过验证的 Orchestrator 回滚/去重/上下文管理机制，在工具层和 prompt 层完全重写为论文搜索专用。

## 目录结构

```
paper_search_agent/
├── apps/miroflow-agent/
│   ├── conf/
│   │   ├── config.yaml                    # 顶层 Hydra 配置
│   │   ├── agent/
│   │   │   ├── default.yaml               # Agent 默认配置（继承基类）
│   │   │   └── paper_search_agent.yaml    # ⭐ 论文搜索 Agent 配置
│   │   ├── llm/
│   │   │   ├── default.yaml               # 默认 LLM
│   │   │   ├── qwen-3.yaml                # Qwen 系列
│   │   │   ├── qwen3-max.yaml
│   │   │   ├── deepseek-v3-2.yaml         # DeepSeek
│   │   │   ├── gpt-5.yaml
│   │   │   └── claude-3-7.yaml
│   │   └── benchmark/
│   │       └── default.yaml               # 评测集配置
│   ├── src/
│   │   ├── core/                          # 核心引擎
│   │   │   ├── orchestrator.py            # ⭐ ReAct循环、回滚、去重、上下文管理
│   │   │   ├── pipeline.py                # 任务流水线入口
│   │   │   ├── answer_generator.py        # LLM调用、最终答案生成（支持paper_search模式）
│   │   │   ├── tool_executor.py           # 工具调用执行与错误处理
│   │   │   ├── stream_handler.py          # 流式输出事件
│   │   │   ├── query_decomposer.py        # 🆕 查询约束解析 + 中文翻译 + 检索词生成
│   │   │   ├── search_strategy.py         # 🆕 四阶段迭代搜索（initial→gap_fill→citation→done）
│   │   │   └── paper_ranker.py            # 🆕 粗排（元数据）+ 精排（LLM批量打分）
│   │   ├── io/                            # 输入输出
│   │   │   ├── input_handler.py           # 任务输入处理
│   │   │   ├── output_formatter.py        # 输出格式化（含format_paper_result）
│   │   │   ├── paper_output_formatter.py  # 🆕 结构化论文列表JSON格式化
│   │   │   └── paper_evaluator.py         # 🆕 F1评测 + 三层去重 + 效率 + 可解释性
│   │   ├── llm/                           # LLM 客户端
│   │   │   ├── base_client.py             # 抽象基类
│   │   │   ├── factory.py                 # ClientFactory 多provider创建
│   │   │   └── providers/
│   │   │       ├── openai_client.py       # OpenAI 兼容接口（主力：Qwen/DeepSeek）
│   │   │       └── anthropic_client.py    # Anthropic 接口
│   │   ├── config/
│   │   │   └── settings.py                # ⭐ 环境变量 + MCP Server注册（精简后）
│   │   ├── utils/
│   │   │   ├── prompt_utils.py            # ⭐ 系统prompt + 总结prompt（精简后）
│   │   │   ├── paper_search_prompts.py    # 🆕 论文搜索专用prompt模板（6个）
│   │   │   ├── localization_gate_utils.py # ✂️ stub（禁用了，保留兼容）
│   │   │   ├── parsing_utils.py           # LLM响应解析
│   │   │   ├── temperature_utils.py       # 温度策略
│   │   │   └── wrapper_utils.py
│   │   └── logging/
│   │       └── task_logger.py             # 任务日志
│   ├── jsonl_inference/                   # 批量推理
│   │   ├── run_jsonl_inference.py
│   │   └── backfill_from_task_logs.py
│   ├── scripts/
│   │   └── run_jsonl_inference_single_task.sh
│   ├── main.py                            # 单任务入口
│   └── pyproject.toml                     # Python >=3.12 依赖
├── libs/miroflow-tools/
│   └── src/miroflow_tools/
│       ├── manager.py                     # ToolManager：MCP Server 生命周期
│       ├── mcp_servers/                   # MCP 工具
│       │   ├── semantic_scholar_mcp_server.py  # ⭐ S2 API（7个tool函数）
│       │   ├── openalex_mcp_server.py          # ⭐ OpenAlex API（2个tool函数）
│       │   ├── python_mcp_server.py            # 可选：Python代码执行
│       │   ├── vision_mcp_server.py            # 可选：视觉问答
│       │   ├── audio_mcp_server.py             # 可选：语音识别
│       │   ├── reading_mcp_server.py           # 可选：文档读取
│       │   ├── reasoning_mcp_server.py         # 可选：推理
│       │   └── utils/
│       └── dev_mcp_servers/               # 开发工具
│           ├── stateless_python_server.py
│           └── task_planner.py
├── CLAUDE.md                              # 本文件
└── README.md                              # 原项目说明（季军方案）
```

## 核心架构

### ReAct 循环

```
查询输入 → Pipeline → Orchestrator.run_main_agent()
  │
  ├─ 每轮: LLM思考
  │   → 解析 <use_mcp_tool> XML 标签
  │   → ToolManager 执行工具调用（S2 / OpenAlex API）
  │   → 返回结果注入 message_history
  │
  ├─ 收敛条件满足时
  │   → AnswerGenerator.generate_and_finalize_answer()
  │   → is_paper_search=True 时跳过 \boxed{} 提取
  │   → 直接返回 LLM 输出的 JSON 论文列表
  │
  └─ 输出: final_summary (JSON 论文列表) + final_boxed_answer
```

### 论文搜索专用组件

| 组件 | 职责 | 参考思路 |
|------|------|---------|
| `query_decomposer.py` | NL查询→结构化约束 + 中文翻译 + 多角度检索词 | SPAR RefChain |
| `search_strategy.py` | 四阶段迭代：初始搜索→缺口填充→引文扩展→收敛 | PaSa Crawler |
| `paper_ranker.py` | 粗排（元数据打分）+ 精排（LLM批量评分） | PaSa Selector |
| `paper_output_formatter.py` | 格式化 JSON 论文列表 | — |
| `paper_evaluator.py` | F1评测 + 三层去重 + 效率/可解释性评分 | — |

### AnswerGenerator 的 paper_search 模式

`orchestrator.py` 检测到配置中包含 `tool-semantic-scholar` 时自动设置 `is_paper_search=True`：
- 跳过 `\boxed{}` 提取和格式重试逻辑
- LLM 原始输出直接作为 `final_boxed_answer` 返回
- 不调用 `handle_no_context_management_fallback` / `handle_context_management_no_fallback`

### 关键机制（继承自原框架）

1. **回滚（Rollback）**：格式错误 / 拒绝回答时当前轮不提交到记忆
2. **去重（Duplicate Detection）**：`used_queries` 追踪已执行搜索，重复触发回滚
3. **上下文压缩**：`keep_tool_result`(5) 只保留最近 N 条工具结果；`context_compress_limit`(5) 触发收缩
4. **硬上限**：`web_tool_call_hard_limit`(30) `max_turns`(60) 防止无限搜索

## 论文搜索工具（MCP Server）

### Semantic Scholar（7个tool）

| Tool | 用途 |
|------|------|
| `paper_search` | 关键词检索（title+abstract+authors+venue+citation+DOI） |
| `paper_search_bulk` | 批量检索（limit最高100） |
| `get_paper_details` | 单篇论文完整元数据 |
| `get_paper_citations` | 前向引用搜索（谁引用了这篇） |
| `get_paper_references` | 后向引用搜索（这篇引用了谁） |
| `get_recommendations` | 语义相似论文推荐 |
| `search_by_author` | 按作者搜索 |

S2 API 不需要 key 也能用（100 req/5min），有 key 提升到 100 req/s。

### OpenAlex（2个tool）

| Tool | 用途 |
|------|------|
| `openalex_search_works` | 多维度检索（概念级筛选） |
| `openalex_get_work` | 单篇论文详情（含 inverted index abstract 重建） |

## 查询处理流程

```
中文查询 "2020年后图神经网络在药物发现中的应用"
  │
  ├─ query_decomposer.translate_chinese_query()
  │   → english_query: "graph neural network drug discovery application"
  │   → keywords_en: ["GNN", "drug discovery", "molecular property prediction"]
  │
  ├─ query_decomposer.decompose()
  │   → QueryConstraints(
  │       topic_keywords=["graph neural network", "GNN"],
  │       method_constraints=["message passing", "graph convolution"],
  │       dataset_constraints=["drug-target interaction", "molecular benchmark"],
  │       time_range=(2020, 2025),
  │       field_of_study="Computer Science"
  │     )
  │
  ├─ 生成5组检索词:
  │   ["graph neural network drug discovery"]               # 宽泛
  │   ["GNN message passing molecular property prediction"] # 方法导向
  │   ["drug-target interaction graph deep learning benchmark"] # 数据导向
  │   ["molecular GNN attention mechanism"]                 # 同义变体
  │   ["geometric deep learning drug discovery application"] # 学术变体
  │
  └─ search_strategy 按阶段调度这些检索词
```

## 论文排序公式

### 粗排（无LLM调用）
```
score = log(citations+1)/log(1001) * 0.25   # 引用数归一化
      + max(0, 1-age/10)              * 0.20   # 年份衰减
      + venue_prestige(venue)         * 0.15   # 顶会加分
      + keyword_match(title, query)   * 0.40   # 标题匹配
```

### 精排（LLM批量打分）
每批 5-10 篇论文，让 LLM 对 title + abstract 进行 1-10 分相关性打分，输出 `{relevanceScore, relevanceReason, matchedAspects}`。

## 输出格式

```json
{
  "query": "原始查询",
  "totalFound": 45,
  "totalRelevant": 15,
  "papers": [
    {
      "rank": 1,
      "title": "...",
      "authors": ["Author1", "Author2"],
      "year": 2024,
      "venue": "NeurIPS",
      "doi": "10.xxx/xxx",
      "paperId": "s2_xxx",
      "relevanceScore": 9.5,
      "relevanceReason": "这篇论文直接讨论了...",
      "matchedAspects": ["GNN", "attention mechanism"],
      "citationCount": 150,
      "abstract": "..."
    }
  ],
  "coverageAnalysis": {
    "topic_GNN": {"covered": true, "paperCount": 8},
    "method_attention": {"covered": true, "paperCount": 5}
  }
}
```

## 评测指标

| 指标 | 权重 | 计算方式 |
|------|------|---------|
| F1 Score | 70% | `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)` |
| 运行效率 | 20% | API调用次数 + Token消耗 + 响应时间 |
| 可解释性 | 10% | relevance_reason 覆盖率 + coverage_analysis |

### 去重策略（三层）
1. DOI 精确匹配
2. 标题 Jaccard 相似度 > 0.85
3. 作者 + 年份 模糊匹配（兜底）

## 环境变量

```bash
# LLM（必需）
API_KEY=                    # LLM API key
BASE_URL=                   # LLM API base URL
LLM_CONFIG=qwen-3           # 对应 conf/llm/qwen-3.yaml

# 学术检索（可选，免费tier可用）
SEMANTIC_SCHOLAR_API_KEY=   # S2 API key（无key：100req/5min）
OPENALEX_EMAIL=             # OpenAlex polite pool email
```

## 运行方式

### 安装
```bash
cd apps/miroflow-agent
uv sync          # Python >=3.12
```

### 单任务
```bash
cd apps/miroflow-agent
python main.py
```

### 批量推理
```bash
cd apps/miroflow-agent
INPUT_JSONL=../../data/queries.jsonl \
LLM_CONFIG=qwen-3 \
API_KEY=your_key \
bash scripts/run_jsonl_inference_single_task.sh
```

## 开发规范

### 新建 MCP Server
```python
# 1. 复制现有 server 的 FastMCP + aiohttp + tenacity 模式
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("server-name")

@mcp.tool()
async def my_tool(param: str) -> str:
    """Tool description."""
    return json.dumps(result, ensure_ascii=False)

if __name__ == "__main__":
    mcp.run()

# 2. 在 settings.py 中注册
# 3. 在 agent YAML 的 tools 列表中添加
```

### 新增 agent type
在 `prompt_utils.py` 中同时更新：
- `generate_agent_specific_system_prompt()` — 添加 agent_type 分支
- `generate_agent_summarize_prompt()` — 添加总结 prompt 分支

### 注意事项
- **MCP Server 的 tool 函数必须是 async**
- **工具结果超 100K 字符会被 `output_formatter.py` 截断**
- **OpenAlex abstract 是 inverted index 格式**，`openalex_mcp_server.py` 已自动重建
- **S2 API 返回的 abstract 直接可用**，不需要二次 scrape
- **localization_gate 已禁用**（stub），论文搜索不需要跨语言实体校验
