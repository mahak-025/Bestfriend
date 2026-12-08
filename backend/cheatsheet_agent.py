from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from rag import llm                       # same Groq LLM
from workflow_agent import get_condensed  # reuse: full content of a source

MAX_WORDS = 2   # every key point may have at most this many words

PROMPT = ChatPromptTemplate.from_template(
    """You are a revision cheatsheet maker.
Read the content below and extract ONLY the most important key points, grouped topic-wise.

Rules:
- 3 to 8 topics, in the order they appear in the content.
- Each topic name: maximum 4 words.
- Each topic has 3 to 8 key points.
- EVERY key point must be only 1 or 2 words (keywords, terms, names, formulas). No sentences.
- Use only what is in the content. Do not invent anything.
- Return ONLY valid JSON in exactly this shape, nothing else:
{{"title": "short title",
  "topics": [{{"topic": "Topic name", "points": ["Keyword", "Two words"]}}]}}

Content:
{content}"""
)

chain = PROMPT | llm | JsonOutputParser()


def clean(data):
    """Enforce the rules in Python: drop long/duplicate points, drop weak topics."""
    if not isinstance(data, dict):
        return []

    topics = []
    for t in data.get("topics", []):
        if not isinstance(t, dict):
            continue
        name = str(t.get("topic", "")).strip()

        seen, points = set(), []
        for p in t.get("points", []):
            p = str(p).strip().strip("-•* ").rstrip(".")
            if p and len(p.split()) <= MAX_WORDS and p.lower() not in seen:
                seen.add(p.lower())
                points.append(p)

        if name and len(points) >= 2:
            topics.append({"topic": name, "points": points})
    return topics


def build_cheatsheet(source, max_tries=2):
    """Returns {"title": str|None, "topics": list, "error": str|None}"""
    try:
        content = get_condensed(source)
    except Exception as e:
        return {"title": None, "topics": [], "error": f"Could not read content: {e}"}

    if not content.strip():
        return {"title": None, "topics": [], "error": "No content found for this source."}

    problem = "Unknown error"
    for _ in range(max_tries):
        try:
            data = chain.invoke({"content": content})
        except Exception as e:
            problem = f"Model call or JSON parsing failed: {e}"
            continue

        topics = clean(data)
        if len(topics) >= 2:
            return {"title": data.get("title", "Cheatsheet"), "topics": topics, "error": None}
        problem = "Model returned too few valid topics or key points"

    return {"title": None, "topics": [], "error": f"Could not build a cheatsheet: {problem}"}