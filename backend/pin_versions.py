from importlib.metadata import version, PackageNotFoundError

# name in pip -> name written in requirements.txt
PACKAGES = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn[standard]",
    "python-multipart": "python-multipart",
    "python-dotenv": "python-dotenv",
    "pydantic": "pydantic",
    "langchain-core": "langchain-core",
    "langchain-community": "langchain-community",
    "langchain-text-splitters": "langchain-text-splitters",
    "langchain-chroma": "langchain-chroma",
    "langchain-groq": "langchain-groq",
    "pypdf": "pypdf",
    "youtube-transcript-api": "youtube-transcript-api",
    "fastembed": "fastembed",
}

lines, missing = [], []
for dist, written in PACKAGES.items():
    try:
        lines.append(f"{written}=={version(dist)}")
    except PackageNotFoundError:
        missing.append(dist)

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
if missing:
    print("\nNOT INSTALLED (install these first, then run again):", ", ".join(missing))