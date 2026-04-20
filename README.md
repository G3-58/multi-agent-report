# Multi-Agent Report Generator

Give it a topic → five specialized agents collaborate to produce a structured research report.  
输入一个主题，五个专业 Agent 协作，自动生成结构化研究报告。

## Architecture | 架构

```
                    ┌─────────────┐
         topic ──▶  │   Planner   │  Decomposes topic into 3–5 sub-questions
                    └──────┬──────┘
                           │ sub_questions[]
                    ┌──────▼──────┐
          ┌────────▶│  Researcher │  Answers each sub-question independently
          │         └──────┬──────┘
          │                │ research_results[]
          │         ┌──────▼──────┐
          │         │ Synthesizer │  Merges answers into coherent draft sections
          │         └──────┬──────┘
          │                │ draft_sections[]
          │         ┌──────▼──────┐
          │         │   Critic    │  Reviews draft; flags gaps & issues
          │         └──────┬──────┘
          │           approved?
          │    No ◀──────┤├──────▶ Yes
          └─────────── revise      ┌──────▼──────┐
                                   │   Writer    │  Final polished Markdown report
                                   └─────────────┘
```

| Agent | Role |
|---|---|
| **Planner** | Decomposes topic into focused sub-questions |
| **Researcher** | Answers each sub-question with detail & examples |
| **Synthesizer** | Merges findings into coherent, non-redundant sections |
| **Critic** | Reviews for completeness, accuracy, coherence — approves or requests revision |
| **Writer** | Produces the final publication-ready Markdown report |

The **Critic → Researcher feedback loop** is the core design: the system self-improves until quality standards are met (or `max_iterations` is reached).

## Quick Start

```bash
git clone https://github.com/G3-58/multi-agent-report.git
cd multi-agent-report
pip install -r requirements.txt
cp .env.example .env    # add your DASHSCOPE_API_KEY

# Interactive mode
python agent.py

# One-shot mode
python agent.py --topic "RAG 检索增强生成技术综述"

# Save to file
python agent.py --topic "AI Agent 的记忆机制" --output report.md

# Limit revision cycles (default: 2)
python agent.py --topic "大模型对齐技术" --max-iter 1
```

## Example Output

```
Topic: "电商 AI 应用现状与趋势"

[Planner]     Generated 4 sub-questions
[Researcher]  Answering 4 questions (iteration 1)
[Synthesizer] Produced 4 sections
[Critic]      🔄 NEEDS REVISION — "Missing coverage of live-streaming commerce"
[Researcher]  Answering 4 questions (iteration 2)
[Synthesizer] Produced 4 sections
[Critic]      ✅ APPROVED
[Writer]      ✅ Report complete

# 电商 AI 应用现状与趋势

## 摘要
AI 技术正在重塑电商全链路...

## 一、智能推荐与个性化
...
## 二、AIGC 内容营销
...
## 关键结论
- 电商 AI 应用已从效率工具升级为增长引擎...
```

## Key Design Patterns | 核心设计

| Pattern | Where | Why |
|---|---|---|
| **Decompose & Conquer** | Planner | Breaks hard problems into tractable sub-tasks |
| **Independent Parallel Research** | Researcher | Each sub-question answered in isolation → no cross-contamination |
| **State Accumulator** | `research_results` with `operator.add` | Preserves all iterations for comparison |
| **Critic-in-the-Loop** | Critic → conditional edge | Self-evaluation before output; replaces human review |
| **Graceful Degradation** | `max_iterations` cap | Prevents infinite loops; always produces output |

## Customization

**Swap the LLM**: replace `ChatTongyi` in `make_llm()` with any LangChain-compatible model (OpenAI, Anthropic, local Ollama).

**Add web search**: inject a search tool into `researcher_node` to ground answers in real-time data.

**Adjust quality bar**: edit the Critic prompt to be more/less strict, or add domain-specific criteria.

**Persist outputs**: pass `--output filename.md` to save reports automatically.

## Tech Stack

- **LangGraph** ≥ 0.1 — stateful multi-agent orchestration
- **LangChain** ≥ 0.2 — LLM abstraction & prompt management
- **Qwen (通义千问)** — underlying LLM via DashScope API

---

*Related projects: [ecom-competitor-agent](https://github.com/G3-58/ecom-competitor-agent) · [llm-agent-playground](https://github.com/G3-58/llm-agent-playground)*
