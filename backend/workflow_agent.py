import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from indexing import _get_vectorstore as vectorstore
from rag import llm   # same LLM (Groq) that the chat uses

MAX_DIRECT_CHARS = 15000   # below this, send the full text in one call
BATCH_CHARS = 10000        # size of each part when the content is long
MAX_BATCHES = 12           # cap on number of parts for very large documents


# ---------------------------------------------------------------
# Step 1: read the FULL content of one source from the vector DB
# ---------------------------------------------------------------
def get_source_text(source):
    data = vectorstore().get(where={"source": source}, include=["documents", "metadatas"])
    items = list(zip(data["documents"], data["metadatas"]))

    # keep the original reading order: PDF -> page number, YouTube -> start time
    items.sort(key=lambda x: x[1].get("page", x[1].get("start", 0)))

    seen, parts = set(), []
    for text, _ in items:
        if text not in seen:          # skip duplicate chunks (same video added twice)
            seen.add(text)
            parts.append(text)
    return "\n".join(parts)


# ---------------------------------------------------------------
# Step 2: shrink long content into key points
# ---------------------------------------------------------------
SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """Summarize the main points of this part of a longer document, in the order
they are explained. Use bullet points only, maximum 120 words.

{text}"""
)
summary_chain = SUMMARY_PROMPT | llm | StrOutputParser()


def condense(text):
    if len(text) <= MAX_DIRECT_CHARS:
        return text

    batches = [text[i:i + BATCH_CHARS] for i in range(0, len(text), BATCH_CHARS)]
    if len(batches) > MAX_BATCHES:    # very large document: sample evenly
        step = len(batches) / MAX_BATCHES
        batches = [batches[int(i * step)] for i in range(MAX_BATCHES)]

    return "\n".join(summary_chain.invoke({"text": b}) for b in batches)


# ---------------------------------------------------------------
# Step 3: ask the LLM for the workflow as JSON
# ---------------------------------------------------------------
PLAN_PROMPT = ChatPromptTemplate.from_template(
    """You are a workflow designer.
Read the content below and create ONE clear, sensible step-by-step workflow
that represents the main process or flow explained in it.

Rules:
- 5 to 12 nodes, in logical order.
- Each label must be at most 6 words.
- Use type "decision" only for real yes/no checks, and label its outgoing edges "Yes" / "No".
- Every node must be connected. Do not invent steps that are not in the content.
- Return ONLY valid JSON in exactly this shape, nothing else:
{{"title": "short title",
  "nodes": [{{"id": "n1", "label": "Step name", "type": "step"}}],
  "edges": [{{"from": "n1", "to": "n2", "label": ""}}]}}

Content:
{content}"""
)
plan_chain = PLAN_PROMPT | llm | JsonOutputParser()


def _clean_id(x):
    return re.sub(r"\W", "_", str(x))


def validate(plan):
    """Reviewer step: returns (ok, problem)."""
    if not isinstance(plan, dict):
        return False, "Output is not a JSON object"
    nodes = plan.get("nodes", [])
    edges = plan.get("edges", [])
    if len(nodes) < 3:
        return False, "Too few steps"
    if not edges:
        return False, "No connections between steps"
    ids = {_clean_id(n.get("id")) for n in nodes}
    for e in edges:
        if _clean_id(e.get("from")) not in ids or _clean_id(e.get("to")) not in ids:
            return False, "A connection points to a missing step"
    return True, None


def to_dot(plan):
    """Convert plan JSON into Graphviz DOT text (no LLM syntax errors possible)."""
    lines = [
        "digraph G {",
        "rankdir=TB;",
        'node [shape=box, style="rounded,filled", fillcolor="#E8F0FE", fontname="Helvetica"];',
    ]
    for n in plan["nodes"]:
        nid = _clean_id(n["id"])
        label = str(n.get("label", "")).replace('"', "'")
        if n.get("type") == "decision":
            lines.append(f'{nid} [label="{label}", shape=diamond, fillcolor="#FFF4CC"];')
        else:
            lines.append(f'{nid} [label="{label}"];')
    for e in plan["edges"]:
        lab = str(e.get("label", "")).replace('"', "'")
        lines.append(f'{_clean_id(e["from"])} -> {_clean_id(e["to"])} [label="{lab}"];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------
def build_workflow(source, max_tries=2):
    """Returns {"plan": dict|None, "dot": str|None, "error": str|None}"""
    try:
        content = get_condensed(source)
        if not content.strip():
            return {"plan": None, "dot": None, "error": "No content found for this source."}
    except Exception as e:
        return {"plan": None, "dot": None, "error": f"Could not read content: {e}"}

    problem = "Unknown error"
    for _ in range(max_tries):
        try:
            plan = plan_chain.invoke({"content": content})
        except Exception as e:
            problem = f"Model call or JSON parsing failed: {e}"
            continue

        ok, problem = validate(plan)
        if ok:
            return {"plan": plan, "dot": to_dot(plan), "error": None}

    return {"plan": None, "dot": None, "error": f"Could not build a valid workflow: {problem}"}

_condensed_cache = {}


def get_condensed(source):
    """Full content of a source, condensed once and cached."""
    if source not in _condensed_cache:
        text = get_source_text(source)
        if not text.strip():
            return ""
        _condensed_cache[source] = condense(text)
    return _condensed_cache[source]