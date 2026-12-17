from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(BASE_DIR / "data" / "chroma_db")
COLLECTION_NAME = "knowledge_chunks"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen2.5:7b"