from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from chatbot.utils.custom_prompt import CustomPrompt
from langchain_core.runnables import RunnableSequence
import re

class GradeDocumentModel(BaseModel):
    binary_score: str = Field(description="Các tài liệu có liên quan đến câu hỏi, 'yes' or 'no'")
    relevant_sections: list = Field(description="Các đoạn văn bản liên quan đến câu hỏi", default=[])
    document_link: str = Field(description="Link đến văn bản liên quan, nếu có", default="")
    references: list = Field(description="Danh sách tham chiếu (Luật, Chương, Điều)", default=[])

class DocumentGrader:
    def __init__(self, llm, model_api_key: str = None) -> None:
        structured_output = llm.with_structured_output(GradeDocumentModel)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", CustomPrompt.GRADE_DOCUMENT_PROMPT + """
                Khi đánh giá tài liệu, hãy thực hiện các bước sau:
                1. Trích xuất các đoạn văn bản cụ thể liên quan đến câu hỏi (nếu có).
                2. Tìm link văn bản (URL) trong nội dung tài liệu:
                   - Tìm tất cả các URL bằng cách sử dụng mẫu (https?://[^\s]+).
                   - Ưu tiên link có từ khóa như 'vbpq-toan-van', 'toan-van', hoặc 'chi-tiet'.
                   - Nếu nội dung chứa dòng 'URL văn bản chi tiết: [URL]', sử dụng URL này làm ưu tiên cao nhất.
                   - Nếu không tìm thấy link, trả về document_link là chuỗi rỗng ("").
                3. Xác định các tham chiếu cụ thể như 'Luật số X, Chương Y, Điều Z' nếu có trong tài liệu.
                Trả về kết quả với các trường: binary_score, relevant_sections, document_link, references.
                """),
                ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")
            ]
        )

        self.chain = prompt | structured_output

    def get_chain(self) -> RunnableSequence:
        return self.chain