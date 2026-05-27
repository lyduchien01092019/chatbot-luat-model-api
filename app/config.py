from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    API_KEY: str
    KEY_API_GPT: str
    KEY_API: str = ""  # For Google Gemini, optional
    LLM_NAME: str
    OPENAI_LLM: str
    GOOGLE_LLM: str
    NUM_DOC: str
    LOCAL_EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    JUDGMENT_VECTOR_PATH: str = "demo/datatin_vector"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()