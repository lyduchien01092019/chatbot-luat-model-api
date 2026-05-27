from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    # Fallback cho các môi trường chưa cài langchain-huggingface.
    from langchain_community.embeddings import HuggingFaceEmbeddings


class ServiceManager:
    def __init__(self, model_api_key: str = None):
        self.model_api_key = model_api_key

    def get_embedding_model(self, embedding_model_name: str):
        embedding_model_name = (embedding_model_name or "").lower()

        if embedding_model_name == "openai":
            api_key = self.model_api_key
            if not api_key:
                raise ValueError("API Key cho OpenAI không được cung cấp")
            return OpenAIEmbeddings(openai_api_key=api_key)

        elif embedding_model_name == "gemini":
            api_key = self.model_api_key
            if not api_key:
                raise ValueError("API Key cho Gemini không được cung cấp")
            return GoogleGenerativeAIEmbeddings(google_api_key=api_key, model="models/gemini-embedding-001")

        elif embedding_model_name in ["local", "huggingface", "sentence-transformers"]:
            # Dùng riêng cho demo/datatin_vector.
            # datatin_vector của bạn được build bằng local embedding 384 chiều, nên khi search
            # bắt buộc phải dùng đúng model này, không dùng OpenAI/Gemini embedding 1536 chiều.
            local_model = getattr(
                settings,
                "LOCAL_EMBEDDING_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            return HuggingFaceEmbeddings(
                model_name=local_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": False},
            )

        else:
            raise ValueError(f"Mô hình embedding {embedding_model_name} không được hỗ trợ")
