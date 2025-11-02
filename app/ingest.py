from pathlib import Path
from .retriever import HybridIndex
from .config import settings

def run_ingest(data_dir: str | None = None):
    data_dir = data_dir or settings.DATA_DIR
    Path(settings.INDEX_DIR).mkdir(parents=True, exist_ok=True)
    idx = HybridIndex()
    idx.build_from_dir(data_dir)
    print(f"Indexed {len(idx.texts)} chunks from {data_dir}")

if __name__ == "__main__":
    run_ingest()
