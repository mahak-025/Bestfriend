import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import (
    BackgroundTasks, Depends, FastAPI, File, Header,
    HTTPException, Request, UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from indexing import add_pdf, add_youtube, _get_vectorstore
from rag import ask, is_smalltalk
from workflow_agent import build_workflow
from cheatsheet_agent import build_cheatsheet

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend", "static"))

DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
REGISTRY_FILE = os.path.join(DATA_DIR, "sources.json")
REVIEWS_FILE = os.path.join(DATA_DIR, "reviews.json")
os.makedirs(UPLOAD_DIR, exist_ok=True)

print("Frontend folder:", FRONTEND_DIR, "| exists:", os.path.isdir(FRONTEND_DIR))

app = FastAPI(title="Besfriend RAG API")

# Pre-warm embeddings model on startup to avoid 502 on first request
@app.on_event("startup")
async def warmup_embeddings():
    import threading
    def _warm():
        try:
            print("[startup] Warming up embeddings...")
            _get_vectorstore()
            print("[startup] Embeddings ready")
        except Exception as e:
            print(f"[startup] Warmup failed: {e}")
    threading.Thread(target=_warm, daemon=True).start()

# Needed only if the frontend is hosted on a different domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

registry_lock = threading.Lock()
reviews_lock = threading.Lock()
build_lock = threading.Lock()     # one LLM build at a time (also protects the condense cache)
workflow_cache = {}
cheatsheet_cache = {}
last_review_at = {}
REVIEW_COOLDOWN = 30              # seconds between reviews from the same visitor


# ---------------------------------------------------------------
# JSON file helpers
# ---------------------------------------------------------------
def load_json(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------
# Who is this visitor? (anonymous client id sent by the browser)
# ---------------------------------------------------------------
def get_owner(x_client_id: Optional[str] = Header(None)):
    if not x_client_id or not re.fullmatch(r"[A-Za-z0-9-]{8,64}", x_client_id):
        raise HTTPException(400, "Missing or invalid client id.")
    return x_client_id


# ---------------------------------------------------------------
# Source registry: every source belongs to exactly one owner
# ---------------------------------------------------------------
def user_sources(owner):
    return {s["id"]: s for s in load_json(REGISTRY_FILE) if s.get("owner") == owner}


def find_source(source_id, owner):
    s = user_sources(owner).get(source_id)
    if not s:
        raise HTTPException(404, "Source not found")
    return s


def public(s):
    return {"id": s["id"], "label": s["label"], "type": s["type"]}


def register(item):
    with registry_lock:
        items = load_json(REGISTRY_FILE)
        items.append(item)
        save_json(REGISTRY_FILE, items)


# ---------------------------------------------------------------
# Cached builders (errors are never cached, so "Try again" works)
# ---------------------------------------------------------------
def get_workflow(source_id, source):
    with build_lock:
        cached = workflow_cache.get(source_id)
        if cached:
            return cached
        res = build_workflow(source)
        if not res["error"]:
            workflow_cache[source_id] = res
        return res


def get_cheatsheet(source_id, source):
    with build_lock:
        cached = cheatsheet_cache.get(source_id)
        if cached:
            return cached
        res = build_cheatsheet(source)
        if not res["error"]:
            cheatsheet_cache[source_id] = res
        return res


def prebuild(source_id, source):
    """Runs in the background right after a source is added."""
    get_workflow(source_id, source)


# ---------------------------------------------------------------
# Endpoints: sources (only the caller's own)
# ---------------------------------------------------------------
@app.get("/api/sources")
def list_sources(owner: str = Depends(get_owner)):
    return [public(s) for s in user_sources(owner).values()]


@app.post("/api/sources/pdf")
def upload_pdf(
    background: BackgroundTasks,
    owner: str = Depends(get_owner),
    file: UploadFile = File(...),
):
    name = file.filename or "document.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")

    uid = uuid.uuid4().hex[:8]
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    path = os.path.join(UPLOAD_DIR, f"{uid}_{safe}")
    with open(path, "wb") as f:
        f.write(file.file.read())

    try:
        add_pdf(path)
    except Exception as e:
        raise HTTPException(500, f"Could not add PDF: {e}")

    item = {"id": uid, "label": name, "source": path, "type": "pdf", "owner": owner}
    register(item)
    background.add_task(prebuild, uid, path)
    return public(item)


class YouTubeIn(BaseModel):
    url: str


@app.post("/api/sources/youtube")
def add_video(
    body: YouTubeIn,
    background: BackgroundTasks,
    owner: str = Depends(get_owner),
):
    url = body.url.strip()
    if not url:
        raise HTTPException(400, "Please paste a YouTube URL.")

    registry = load_json(REGISTRY_FILE)

    # this visitor already added it
    for s in registry:
        if s["source"] == url and s.get("owner") == owner:
            return public(s)

    # index only once, even if different visitors add the same public video
    if not any(s["source"] == url for s in registry):
        try:
            add_youtube(url)
        except Exception as e:
            raise HTTPException(400, f"Could not add video: {e}")

    uid = uuid.uuid4().hex[:8]
    item = {"id": uid, "label": url, "source": url, "type": "youtube", "owner": owner}
    register(item)
    background.add_task(prebuild, uid, url)
    return public(item)


# ---------------------------------------------------------------
# Endpoint: chat (searches only the caller's own sources)
# ---------------------------------------------------------------
class ChatIn(BaseModel):
    question: str
    source_ids: List[str] = []
    source_type: Optional[str] = None    # "pdf" | "youtube" | None


@app.post("/api/chat")
def chat(body: ChatIn, owner: str = Depends(get_owner)):
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Please type a question.")

    mine = user_sources(owner)
    if body.source_ids:
        keys = [mine[i]["source"] for i in body.source_ids if i in mine]
    else:
        keys = [s["source"] for s in mine.values()]

    # greetings work even before anything is added
    if not keys and not is_smalltalk(q):
        raise HTTPException(400, "Please add a PDF or a YouTube video first.")

    stype = body.source_type if body.source_type in ("pdf", "youtube") else None
    try:
        answer, sources = ask(q, source_type=stype, source_ids=keys)
    except Exception as e:
        raise HTTPException(500, str(e))
    return {"answer": answer, "sources": sources}


# ---------------------------------------------------------------
# Endpoints: agents (only for the caller's own sources)
# ---------------------------------------------------------------
@app.get("/api/workflow/{source_id}")
def workflow(source_id: str, owner: str = Depends(get_owner)):
    s = find_source(source_id, owner)
    res = get_workflow(source_id, s["source"])
    if res["error"]:
        raise HTTPException(502, res["error"])
    return {"title": res["plan"].get("title", "Workflow"), "plan": res["plan"]}


@app.get("/api/cheatsheet/{source_id}")
def cheatsheet(source_id: str, owner: str = Depends(get_owner)):
    s = find_source(source_id, owner)
    res = get_cheatsheet(source_id, s["source"])
    if res["error"]:
        raise HTTPException(502, res["error"])
    return {"title": res["title"], "topics": res["topics"]}


# ---------------------------------------------------------------
# Endpoints: reviews (public, shown to every visitor)
# ---------------------------------------------------------------
class ReviewIn(BaseModel):
    name: str
    rating: int
    comment: str


@app.get("/api/reviews")
def get_reviews():
    items = load_json(REVIEWS_FILE)
    items.sort(key=lambda r: r["created_at"], reverse=True)
    count = len(items)
    average = round(sum(r["rating"] for r in items) / count, 1) if count else 0
    return {"average": average, "count": count, "reviews": items[:200]}


@app.post("/api/reviews")
def post_review(
    body: ReviewIn,
    request: Request,
    x_client_id: Optional[str] = Header(None),
):
    name = body.name.strip()
    comment = body.comment.strip()
    if not 1 <= len(name) <= 40:
        raise HTTPException(400, "Name must be 1 to 40 characters.")
    if not 1 <= len(comment) <= 500:
        raise HTTPException(400, "Review must be 1 to 500 characters.")
    if not 1 <= body.rating <= 5:
        raise HTTPException(400, "Rating must be between 1 and 5.")

    who = x_client_id or (request.client.host if request.client else "unknown")
    now = time.time()
    if now - last_review_at.get(who, 0) < REVIEW_COOLDOWN:
        raise HTTPException(429, "Please wait a little before posting another review.")

    item = {
        "id": uuid.uuid4().hex[:8],
        "name": name,
        "rating": body.rating,
        "comment": comment,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with reviews_lock:
        items = load_json(REVIEWS_FILE)
        items.append(item)
        save_json(REVIEWS_FILE, items)
    last_review_at[who] = now
    return item


# Must be the LAST line: serves frontend/static (index.html, reviews.html)
@app.get("/api/health")
def health():
    return {"status": "ok"}


# Serve frontend from Render (static files)
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")