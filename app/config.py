from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GROQ_API_KEY: str
    EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANK_MODEL: str = "BAAI/bge-reranker-base"
    NLI_MODEL: str = "cross-encoder/nli-deberta-v3-base"
    LLM_MODEL: str = "llama-3.3-70b-versatile"

    # retrieval knobs
    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 120
    TOP_K_BM25: int = 12
    TOP_K_DENSE: int = 12
    FUSION_K: int = 8
    RRF_K: int = 60

    PRICE_IN_PER_1K: float = 0.0
    PRICE_OUT_PER_1K: float = 0.0

    # paths
    DATA_DIR: str = "data/sample"
    INDEX_DIR: str = "data/index"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
