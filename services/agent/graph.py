# services/agent/graph.py
# LangGraph state machine: decompose → retrieve → grade → (rewrite →) synthesize

import os
import httpx
from typing import TypedDict
from langgraph.graph import StateGraph, END

from services.agent.nodes.decomposer  import decompose
from services.agent.nodes.grader      import grade
from services.agent.nodes.rewriter    import rewrite
from services.agent.nodes.synthesizer import synthesize

RETRIEVER_URL = os.getenv("RETRIEVER_URL", "http://localhost:8002")
MAX_REWRITES  = 2

# ── STATE SCHEMA ──────────────────────────────────────────────
class AgentState(TypedDict):
    query:           str
    sub_questions:   list[str]
    retrieved_chunks: dict   # {sub_question: [chunk]}
    relevant_chunks:  dict   # {sub_question: [chunk]}
    needs_rewrite:   list[str]
    rewrite_counts:  dict    # {sub_question: int}
    rewritten:       list[str]
    answer:          str
    citations:       list[str]

# ── RETRIEVER NODE ────────────────────────────────────────────
def retrieve(state: AgentState) -> AgentState:
    """Retrieve chunks cho từng sub_question."""
    sub_questions    = state["sub_questions"]
    retrieved_chunks = state.get("retrieved_chunks", {})

    for sq in sub_questions:
        if sq in retrieved_chunks:
            continue   # đã retrieve rồi, skip

        try:
            resp = httpx.post(
                f"{RETRIEVER_URL}/retrieve",
                json={"query": sq, "filter_phat": True, "top_k": 5},
                timeout=15.0
            )
            resp.raise_for_status()
            chunks = resp.json().get("results", [])
        except Exception as e:
            print(f"[retriever node] error for '{sq[:40]}': {e}")
            chunks = []

        retrieved_chunks[sq] = chunks
        print(f"[retriever node] '{sq[:40]}...' → {len(chunks)} chunks")

    return {**state, "retrieved_chunks": retrieved_chunks}

# ── ROUTING ───────────────────────────────────────────────────
def should_rewrite(state: AgentState) -> str:
    needs_rewrite  = state.get("needs_rewrite", [])
    rewrite_counts = state.get("rewrite_counts", {})

    # lọc những sub-question chưa đạt max rewrites
    actionable = [
        sq for sq in needs_rewrite
        if rewrite_counts.get(sq, 0) < MAX_REWRITES
    ]

    if actionable:
        return "rewrite"
    return "synthesize"

# ── BUILD GRAPH ───────────────────────────────────────────────
def build_graph() -> StateGraph:
    g = StateGraph(AgentState)

    g.add_node("decompose",  decompose)
    g.add_node("retrieve",   retrieve)
    g.add_node("grade",      grade)
    g.add_node("rewrite",    rewrite)
    g.add_node("synthesize", synthesize)

    g.set_entry_point("decompose")
    g.add_edge("decompose", "retrieve")
    g.add_edge("retrieve",  "grade")

    g.add_conditional_edges(
        "grade",
        should_rewrite,
        {"rewrite": "rewrite", "synthesize": "synthesize"}
    )

    g.add_edge("rewrite",   "retrieve")
    g.add_edge("synthesize", END)

    return g.compile()

# singleton — compile một lần khi import
agent_graph = build_graph()

# ── FASTAPI ENTRY ─────────────────────────────────────────────
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Agent Service")

class AgentRequest(BaseModel):
    query: str

class AgentResponse(BaseModel):
    query:     str
    answer:    str
    citations: list[str] = []

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/run", response_model=AgentResponse)
def run(req: AgentRequest):
    initial_state: AgentState = {
        "query":            req.query,
        "sub_questions":    [],
        "retrieved_chunks": {},
        "relevant_chunks":  {},
        "needs_rewrite":    [],
        "rewrite_counts":   {},
        "rewritten":        [],
        "answer":           "",
        "citations":        [],
    }

    final = agent_graph.invoke(initial_state)

    return AgentResponse(
        query=req.query,
        answer=final.get("answer", ""),
        citations=final.get("citations", []),
    )