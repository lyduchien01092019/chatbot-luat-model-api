from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings

class LLM:
    def __init__(self, temperature: float = 0.01, max_tokens: int = 4096, n_ctx: int = 4096, model_api_key: str = None) -> None:
        self.temperature = temperature
        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.model = ""
        self.model_api_key = model_api_key

    def open_ai(self):
        api_key = self.model_api_key
        if not api_key:
            raise ValueError("API Key cho OpenAI không được cung cấp")
        llm = ChatOpenAI(
            openai_api_key=api_key,
            model=settings.OPENAI_LLM or "gpt-4o-mini",  # Fallback nếu không có llm_name
            temperature=self.temperature,
        )
        return llm

    def gemini(self):
        api_key = self.model_api_key
        if not api_key:
            raise ValueError("API Key cho Gemini không được cung cấp")
        llm = ChatGoogleGenerativeAI(
            google_api_key=api_key,
            #model=settings.GOOGLE_LLM or "gemini-pro",  # Fallback nếu không có llm_name  
            model=settings.GOOGLE_LLM or "gemini-2.5-flash",
            temperature=self.temperature,
        )
        return llm

    def get_llm(self, llm_name: str):
        if llm_name == "openai":
            return self.open_ai()
        elif llm_name == "gemini":
            return self.gemini()
        else:
            return self.open_ai()