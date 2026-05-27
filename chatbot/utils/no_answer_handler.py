from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import StrOutputParser
from chatbot.utils.custom_prompt import CustomPrompt

class NoAnswerHandler:
    def __init__(self, llm, model_api_key: str = None) -> None:
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", CustomPrompt.HANDLE_NO_ANSWER),
            ("human", "Câu hỏi: {question}")
        ])
        self.llm = llm
        self.chain = self.prompt | llm | StrOutputParser()

    def get_chain(self) -> RunnableSequence:
        return self.chain