import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi


def load_pdf(path):
    docs = PyPDFLoader(path).load()
    for d in docs:
        d.metadata["type"] = "pdf"
        d.metadata["source"] = path
        # PyPDFLoader already "page" metadata deta hai
    return docs


def get_video_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    if not m:
        raise ValueError("Valid YouTube URL nahi hai")
    return m.group(1)


def load_youtube(url, window_sec=45):
    video_id = get_video_id(url)
    transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])

    docs, buffer, start = [], [], None
    for snip in transcript:
        if start is None:
            start = snip.start
        buffer.append(snip.text)

        # ~45 sec ki lines ek chunk mein group karo
        if snip.start - start >= window_sec:
            docs.append(Document(
                page_content=" ".join(buffer),
                metadata={
                    "type": "youtube",
                    "source": url,
                    "video_id": video_id,
                    "start": int(start),
                },
            ))
            buffer, start = [], None

    if buffer:  # bacha hua last part
        docs.append(Document(
            page_content=" ".join(buffer),
            metadata={"type": "youtube", "source": url,
                      "video_id": video_id, "start": int(start)},
        ))
    return docs