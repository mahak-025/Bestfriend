import os
import re

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from indexing import _get_vectorstore as vectorstore

load_dotenv()

# ---------------------------------------------------------------
# LLM (Groq). Models come from .env so they are easy to swap:
#   GROQ_MODEL=llama-3.1-8b-instant
#   GROQ_FALLBACK_MODEL=qwen/qwen3.8-27b
# ---------------------------------------------------------------
MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "")
MAX_OUT = int(os.getenv("GROQ_MAX_TOKENS", "700"))   # keeps one request under the per-minute output limit


def _make_groq(model, max_tokens):
    kwargs = dict(
        model=model,
        temperature=0,
        max_retries=4,        # short 429s ("try again in 3s") are retried automatically
        timeout=60,
        max_tokens=max_tokens,
    )
    # reasoning options exist only on Qwen; Groq rejects them on other models
    if model.startswith("qwen/"):
        kwargs["reasoning_effort"] = "none"
        kwargs["reasoning_format"] = "hidden"
    return ChatGroq(**kwargs)


llm = _make_groq(MODEL, MAX_OUT)
if FALLBACK_MODEL and FALLBACK_MODEL != MODEL:
    llm = llm.with_fallbacks([_make_groq(FALLBACK_MODEL, MAX_OUT)])   # used if the main model fails

NOT_FOUND = "I could not find this in the documents"
OVERVIEW_NOTE = "📚 Answered from the whole document"


# ---------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------
prompt = ChatPromptTemplate.from_template(
    """You answer questions about the user's PDFs and videos using ONLY the context below.

Rules:
- Use the context to answer. You may combine or infer from it. Example: if the context lists
  the sections of a test and coding is not among them, say coding is not mentioned in the listed sections.
- If the context only partly answers, give what it says and clearly state what is not mentioned.
- Say "I could not find this in the documents" only if the context has nothing related.
- Reply in the same language style as the user (English, Hindi or Hinglish).
- Keep the answer concise (under 150 words) unless the user asks for detail.

Chat history (for reference):
{history}

Context:
{context}

Question: {question}"""
)

rewrite_prompt = ChatPromptTemplate.from_template(
    """Rewrite the user's last message as ONE standalone search query, using the chat history for context.
Keep the same language style (English, Hindi or Hinglish) and keep the important keywords.
Return only the query.

Chat history:
{history}

Last message: {question}"""
)

overview_prompt = ChatPromptTemplate.from_template(
    """Below is the full content (or a condensed version of it) of the user's document(s).
Answer the user's request using ONLY this content.
For requests like "most important question", "summary", "main topics" or "top N", choose the best
items yourself and briefly say why you chose them.
If the content looks like a condensed summary of a long document, say that you are answering
from the main points of the document.
Reply in the same language style as the user (English, Hindi or Hinglish).
Keep the answer concise (under 200 words) unless the user asks for detail.

Chat history (for reference):
{history}

Content:
{content}

Request: {question}"""
)

smalltalk_prompt = ChatPromptTemplate.from_template(
    """You are Besfriend, a friendly study assistant.
You answer questions from the PDFs and YouTube videos the user adds, and you can also
create a workflow diagram and a short cheatsheet for them.
The user sent a greeting or small talk. Reply warmly in 1 to 3 short sentences, in the
same language style as the user (English, Hindi or Hinglish). If it fits, invite them
to add a PDF or a YouTube link and ask a question.

Message: {message}"""
)


# ---------------------------------------------------------------
# Greeting / small talk detection (no retrieval needed for these)
# ---------------------------------------------------------------
_SMALLTALK = re.compile(
    r"^(?:hi+|hello+|hey+|hii+|hola|namaste|yo|sup"
    r"|good\s+(?:morning|afternoon|evening|night)"
    r"|thanks?(?:\s+you)?|thank\s*you|thankyou|ok(?:ay)?|bye|goodbye|see\s+you"
    r"|how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|help"
    r"|kaise\s+ho|kya\s+haal\s+hai|dhanyavad|shukriya)"
    r"(?:\s+(?:there|friend|buddy|bestie|besfriend|everyone|a\s+lot|so\s+much))?[\s!.?]*$",
    re.IGNORECASE,
)


def is_smalltalk(text):
    return bool(_SMALLTALK.match(text.strip()))


# ---------------------------------------------------------------
# Whole-document questions (similarity search cannot answer these)
# ---------------------------------------------------------------
_OVERVIEW = re.compile(
    r"summar|overview|outline|most\s+imp|very\s+imp"
    r"|key\s+points?|main\s+(?:points?|topics?|ideas?)"
    r"|about\s+(?:this|the)\s+(?:pdf|document|doc|video)"
    r"|what\s+is\s+(?:this|the)\s+(?:pdf|document|doc|video)"
    r"|\bsaar\b",
    re.IGNORECASE,
)


def is_overview(text):
    return bool(_OVERVIEW.search(text))


def overview_answer(question, source_keys, hist):
    # imported here to avoid a circular import (workflow_agent imports rag)
    from workflow_agent import get_condensed

    parts = []
    for src in source_keys or []:
        text = get_condensed(src)
        if text.strip():
            parts.append(text)

    content = "\n\n---\n\n".join(parts)[:12000]    # keeps the input small for the free token limits
    if not content.strip():
        return None

    return (overview_prompt | llm | StrOutputParser()).invoke(
        {"content": content, "question": question, "history": hist}
    )


# ---------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------
def _pretty_name(path):
    """Show only the file name (hide server path and the upload id prefix)."""
    name = os.path.basename(str(path))
    return re.sub(r"^[0-9a-f]{8}_", "", name)


def format_docs(docs):
    parts = []
    for d in docs:
        if d.metadata.get("type") == "youtube":
            label = f"[YouTube @ {d.metadata.get('start', 0)}s]"
        else:
            label = f"[PDF page {d.metadata.get('page', '?')}]"
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n".join(parts)


def format_sources(docs):
    seen, out = set(), []
    for d in docs:
        if d.metadata.get("type") == "youtube":
            src = d.metadata["source"]
            sep = "&" if "?" in src else "?"
            item = f"🎥 {src}{sep}t={d.metadata.get('start', 0)}s"
        else:
            page = d.metadata.get("page")
            page = page + 1 if isinstance(page, int) else "?"
            item = f"📄 {_pretty_name(d.metadata['source'])} (page {page})"
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def format_history(history, limit=6):
    lines = []
    for m in (history or [])[-limit:]:
        who = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {str(m.get('content', ''))[:500]}")
    return "\n".join(lines) if lines else "(none)"


# ---------------------------------------------------------------
# Retrieval filter + main entry point
# ---------------------------------------------------------------
def build_filter(source_type=None, source_ids=None):
    conditions = []
    if source_type:
        conditions.append({"type": source_type})
    if source_ids:
        conditions.append({"source": {"$in": source_ids}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def ask(question, source_type=None, source_ids=None, k=8, history=None):
    # 1) Greetings and small talk: friendly reply, no retrieval
    if is_smalltalk(question):
        reply = (smalltalk_prompt | llm.bind(max_tokens=150) | StrOutputParser()).invoke(
            {"message": question}
        )
        return reply, []

    # Safety: an empty list must never mean "search everyone's content"
    if source_ids is not None and len(source_ids) == 0:
        return "Please add a PDF or a YouTube video first.", []

    hist = format_history(history)

    # 2) Whole-document questions: summary, most important, key points...
    if source_ids and is_overview(question):
        ans = overview_answer(question, source_ids, hist)
        if ans:
            return ans, [OVERVIEW_NOTE]

    # 3) Normal question. Short follow-ups become a standalone search query first
    query = question
    if history and len(question.split()) <= 7:
        try:
            query = (rewrite_prompt | llm.bind(max_tokens=60) | StrOutputParser()).invoke(
                {"history": hist, "question": question}
            ).strip() or question
        except Exception:
            query = question

    search_kwargs = {"k": k}
    flt = build_filter(source_type, source_ids)
    if flt:
        search_kwargs["filter"] = flt

    docs = vectorstore().as_retriever(search_kwargs=search_kwargs).invoke(query)

    # Debug: see exactly what the model was given
    print(f"[RAG] query: {query}")
    for d in docs:
        print("   ", d.metadata.get("start", d.metadata.get("page")), "|", d.page_content[:120].replace("\n", " "))

    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question, "history": hist}
    )

    # 4) Nothing relevant found: try the whole document once before giving up
    if NOT_FOUND.lower() in answer.lower() and source_ids:
        ans = overview_answer(question, source_ids, hist)
        if ans and NOT_FOUND.lower() not in ans.lower():
            return ans, [OVERVIEW_NOTE]

    return answer, format_sources(docs)