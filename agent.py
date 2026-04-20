"""
Multi-Agent Research Report Generator
======================================
Five specialized agents collaborate to produce a structured research report
from a single user-provided topic.

Architecture:
  Topic
    │
  [Planner]   ── Decomposes topic into N sub-questions
    │
  [Researcher] ── Answers each sub-question independently
    │
  [Synthesizer]── Merges answers into coherent draft sections
    │
  [Critic]    ── Reviews draft; flags gaps / contradictions
    │
  [Writer]    ── Produces the final polished Markdown report
                  (loops back to Researcher if Critic flags issues)

State shared across all agents via LangGraph's typed StateGraph.

Usage:
  python agent.py                      # interactive mode
  python agent.py --topic "RAG 技术综述"  # one-shot mode
"""

import os
import json
import argparse
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────

def make_llm(temperature: float = 0.7):
    return ChatTongyi(
        model="qwen-plus",
        temperature=temperature,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    )

# ── Shared State ──────────────────────────────────────────────────────────────

class ReportState(TypedDict):
    topic: str                                    # User-supplied research topic
    sub_questions: list[str]                      # Planner output
    research_results: Annotated[list[str], operator.add]  # Researcher output (appended)
    draft_sections: list[str]                     # Synthesizer output
    critic_feedback: str                          # Critic's review
    critic_approved: bool                         # Gate: proceed to Writer?
    final_report: str                             # Writer output
    iteration: Annotated[int, operator.add]       # Loop counter
    max_iterations: int                           # Safety cap


# ── Agent 1: Planner ─────────────────────────────────────────────────────────

planner_prompt = ChatPromptTemplate.from_template("""
You are a research planning expert. Your job: decompose a broad topic into
3–5 focused sub-questions that, when answered together, fully cover the topic.

Topic: {topic}

Rules:
- Each sub-question must be self-contained and answerable independently.
- Cover: definition/background, core mechanisms, applications, limitations, trends.
- Return ONLY a JSON array of strings, e.g. ["Q1", "Q2", "Q3"]
- Write in the same language as the topic.
""")

def planner_node(state: ReportState) -> dict:
    print(f"\n[Planner] Decomposing: '{state['topic']}'")
    llm = make_llm(temperature=0.3)
    resp = (planner_prompt | llm).invoke({"topic": state["topic"]})
    try:
        questions = json.loads(resp.content.strip().strip("```json").strip("```"))
    except json.JSONDecodeError:
        # Fallback: parse line-by-line
        questions = [
            line.lstrip("0123456789.-) ").strip()
            for line in resp.content.splitlines()
            if line.strip()
        ]
    print(f"[Planner] Generated {len(questions)} sub-questions")
    for i, q in enumerate(questions, 1):
        print(f"  Q{i}: {q}")
    return {"sub_questions": questions}


# ── Agent 2: Researcher ──────────────────────────────────────────────────────

researcher_prompt = ChatPromptTemplate.from_template("""
You are a domain expert researcher. Answer the following sub-question thoroughly
and accurately based on your knowledge.

Topic context: {topic}
Sub-question: {question}
Critic feedback from last round (if any): {feedback}

Instructions:
- Be factual, concise, and informative (200–350 words).
- Include specific examples or data points where helpful.
- If the critic flagged issues with this area, address them directly.
- Write in the same language as the topic.
""")

def researcher_node(state: ReportState) -> dict:
    llm = make_llm(temperature=0.6)
    results = []
    feedback = state.get("critic_feedback", "")
    iteration = state.get("iteration", 0)

    print(f"\n[Researcher] Answering {len(state['sub_questions'])} questions "
          f"(iteration {iteration + 1})")

    for i, question in enumerate(state["sub_questions"], 1):
        print(f"  [{i}/{len(state['sub_questions'])}] {question[:60]}...")
        resp = researcher_prompt | llm
        result = resp.invoke({
            "topic": state["topic"],
            "question": question,
            "feedback": feedback if iteration > 0 else "N/A (first pass)",
        })
        results.append(f"## {question}\n\n{result.content.strip()}")

    # research_results uses operator.add reducer — always append
    return {"research_results": results, "iteration": 1}


# ── Agent 3: Synthesizer ─────────────────────────────────────────────────────

synthesizer_prompt = ChatPromptTemplate.from_template("""
You are a technical writer. Synthesize the following research findings into
coherent, logically ordered report sections.

Topic: {topic}
Research findings:
{findings}

Instructions:
- Merge overlapping content; eliminate redundancy.
- Ensure smooth transitions between sections.
- Preserve all key facts and examples.
- Format each section with a clear Markdown heading (##).
- Write in the same language as the topic.
""")

def synthesizer_node(state: ReportState) -> dict:
    llm = make_llm(temperature=0.5)
    # Use only the most recent research batch (last N answers, where N = num questions)
    n = len(state["sub_questions"])
    latest_results = state["research_results"][-n:]
    findings = "\n\n---\n\n".join(latest_results)

    print(f"\n[Synthesizer] Merging {n} research answers into draft...")
    resp = (synthesizer_prompt | llm).invoke({
        "topic": state["topic"],
        "findings": findings,
    })
    sections = resp.content.strip().split("\n## ")
    sections = [s if s.startswith("#") else f"## {s}" for s in sections]
    print(f"[Synthesizer] Produced {len(sections)} sections")
    return {"draft_sections": sections}


# ── Agent 4: Critic ───────────────────────────────────────────────────────────

critic_prompt = ChatPromptTemplate.from_template("""
You are a critical reviewer for research reports. Evaluate the following draft
and decide whether it is ready for final writing.

Topic: {topic}
Draft sections:
{draft}

Evaluate on:
1. Completeness — does it fully address the topic?
2. Accuracy — any obvious errors or unsupported claims?
3. Coherence — does it flow logically?
4. Depth — are key mechanisms / examples / trends covered?

Return JSON:
{{
  "approved": true | false,
  "feedback": "Detailed feedback. If approved=true, write 'Report meets quality standards.'"
}}

Be strict. Approve (true) only if the draft genuinely covers the topic well.
""")

def critic_node(state: ReportState) -> dict:
    llm = make_llm(temperature=0.2)
    draft = "\n\n".join(state["draft_sections"])

    print(f"\n[Critic] Reviewing draft (iteration {state.get('iteration', 1)})...")
    resp = (critic_prompt | llm).invoke({
        "topic": state["topic"],
        "draft": draft[:4000],  # trim to avoid token overflow
    })

    try:
        result = json.loads(resp.content.strip().strip("```json").strip("```"))
        approved = bool(result.get("approved", False))
        feedback = result.get("feedback", "")
    except json.JSONDecodeError:
        approved = True  # parse failure → default to approve
        feedback = "Unable to parse critic response; defaulting to approve."

    status = "✅ APPROVED" if approved else "🔄 NEEDS REVISION"
    print(f"[Critic] {status}")
    if not approved:
        print(f"[Critic] Feedback: {feedback[:200]}...")

    return {"critic_approved": approved, "critic_feedback": feedback}


# ── Agent 5: Writer ───────────────────────────────────────────────────────────

writer_prompt = ChatPromptTemplate.from_template("""
You are a senior technical writer producing the final version of a research report.

Topic: {topic}
Approved draft sections:
{draft}

Produce a complete, publication-ready Markdown report with:
1. A compelling title (# heading)
2. An executive summary (2–3 sentences)
3. All draft sections, polished and properly formatted
4. A "Key Takeaways" section (3–5 bullet points)
5. A brief conclusion paragraph

Standards:
- Professional but accessible tone
- Consistent terminology throughout
- All ## headings properly formatted
- Write in the same language as the topic
""")

def writer_node(state: ReportState) -> dict:
    llm = make_llm(temperature=0.7)
    draft = "\n\n".join(state["draft_sections"])

    print(f"\n[Writer] Producing final report...")
    resp = (writer_prompt | llm).invoke({
        "topic": state["topic"],
        "draft": draft,
    })
    print("[Writer] ✅ Report complete")
    return {"final_report": resp.content.strip()}


# ── Routing Logic ─────────────────────────────────────────────────────────────

def after_critic(state: ReportState) -> str:
    """Route: if approved or max iterations reached → write; else → research again."""
    if state["critic_approved"]:
        return "write"
    if state.get("iteration", 0) >= state.get("max_iterations", 2):
        print(f"[Router] Max iterations reached — proceeding to Writer anyway")
        return "write"
    print(f"[Router] Critic not satisfied — looping back to Researcher")
    return "revise"


# ── Graph Assembly ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(ReportState)

    g.add_node("planner",     planner_node)
    g.add_node("researcher",  researcher_node)
    g.add_node("synthesizer", synthesizer_node)
    g.add_node("critic",      critic_node)
    g.add_node("writer",      writer_node)

    g.add_edge(START,         "planner")
    g.add_edge("planner",     "researcher")
    g.add_edge("researcher",  "synthesizer")
    g.add_edge("synthesizer", "critic")

    g.add_conditional_edges(
        "critic",
        after_critic,
        {"write": "writer", "revise": "researcher"},
    )
    g.add_edge("writer", END)

    return g.compile()


# ── Entry Point ───────────────────────────────────────────────────────────────

def run(topic: str, max_iterations: int = 2) -> str:
    app = build_graph()
    initial_state: ReportState = {
        "topic":            topic,
        "sub_questions":    [],
        "research_results": [],
        "draft_sections":   [],
        "critic_feedback":  "",
        "critic_approved":  False,
        "final_report":     "",
        "iteration":        0,
        "max_iterations":   max_iterations,
    }
    print(f"\n{'='*60}")
    print(f"  Multi-Agent Report Generator")
    print(f"  Topic: {topic}")
    print(f"{'='*60}")

    result = app.invoke(initial_state)
    return result["final_report"]


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Report Generator")
    parser.add_argument("--topic", type=str, default="", help="Research topic")
    parser.add_argument("--max-iter", type=int, default=2,
                        help="Max Critic→Researcher revision cycles (default: 2)")
    parser.add_argument("--output", type=str, default="",
                        help="Save report to file (optional)")
    args = parser.parse_args()

    topic = args.topic or input("请输入研究主题: ").strip()
    if not topic:
        print("Topic cannot be empty.")
        return

    report = run(topic, max_iterations=args.max_iter)

    print(f"\n{'='*60}")
    print("FINAL REPORT")
    print("=" * 60)
    print(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n📄 Report saved to: {args.output}")


if __name__ == "__main__":
    main()
