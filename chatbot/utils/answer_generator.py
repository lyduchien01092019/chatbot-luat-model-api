from chatbot.utils.custom_prompt import CustomPrompt
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import StrOutputParser
import re
from typing import List, Dict, Any
from datetime import datetime

class AnswerGenerator:
    """Lớp tạo câu trả lời pháp lý tự động với thông tin chi tiết"""
    
    def __init__(self, llm, model_api_key: str = None) -> None:
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", CustomPrompt.GENERATE_ANSWER_PROMPT + """
            Hãy cung cấp câu trả lời pháp lý chi tiết, toàn diện, tuân thủ cấu trúc sau:

            YÊU CẦU ĐỊNH DẠNG:
            - Không sử dụng Markdown.
            - Không dùng dấu ** để in đậm.
            - Không dùng dấu * để tạo danh sách.
            - Không dùng dấu # cho tiêu đề.
            - Không dùng dấu ` cho code.
            - Trả lời bằng văn bản thuần túy, tiêu đề viết IN HOA nếu cần.


            DÒNG 1: [Câu trả lời ngắn gọn]
            - Bắt đầu bằng "Theo [tên văn bản]"
            - Ghi rõ Điều/Chương liên quan
            - Ngôn ngữ tự nhiên, chính xác
            
            DÒNG 2: [Tên đầy đủ văn bản]
            - Đúng nguyên văn tên văn bản
            - Kèm số hiệu, ngày ban hành, ngày hiệu lực, cơ quan ban hành

            SAU 2 DÒNG: PHẦN MỞ RỘNG CHI TIẾT
            - Giải thích toàn diện: khái niệm, phạm vi áp dụng, điều kiện cụ thể
            - Trích dẫn đầy đủ các điều luật liên quan
            - Ví dụ thực tế minh họa
            - Thông tin về cơ quan giải quyết và quy trình
            """),
            ("human", "CÂU HỎI: {question}\nNGỮ CẢNH: {context}")
        ])
        self.llm = llm
        self.chain = self.prompt | llm | StrOutputParser()

    def generate_answer(self, question: str, context: str, documents: List = None) -> Dict[str, Any]:
        try:
            enhanced_context = self._enhance_context(context, documents)
            generation = self.chain.invoke({
                "question": question,
                "context": enhanced_context
            })
            formatted_answer = self.format_answer(generation, documents)
            
            return {
                "question": question,
                "answer": formatted_answer["answer"],
                "document_name": formatted_answer["document_name"],
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        except Exception as e:
            return {
                "error": f"Lỗi hệ thống: {str(e)}",
                "message": "Không thể xử lý yêu cầu",
                "suggestion": "Vui lòng thử lại hoặc cung cấp thêm thông tin"
            }

    def format_answer(self, generation: str, documents: List = None) -> Dict[str, Any]:
        cleaned_answer = self._clean_content(generation)
        document_name = ""

        doc_match = re.search(r'Tên văn bản: (.*?)(?:\n|$)', cleaned_answer)
        if doc_match:
            document_name = doc_match.group(1).strip()

        if documents and not document_name:
            doc = documents[0]
            metadata = getattr(doc, 'metadata', {})
            content = getattr(doc, 'page_content', '')

            if not document_name:
                document_name = metadata.get('file_name', metadata.get('source', '').split('/')[-1] if 'source' in metadata else 'Không xác định')
                issuance_match = re.search(r'Ngày ban hành: ([\d/]+)', content)
                effective_match = re.search(r'Ngày hiệu lực: ([\d/]+)', content)
                if issuance_match or effective_match:
                    document_name += f" (Ban hành: {issuance_match.group(1) if issuance_match else 'Không rõ'}, Hiệu lực: {effective_match.group(1) if effective_match else 'Không rõ'})"

        cleaned_answer = re.sub(r'\nLink:.*', '', cleaned_answer)

        return {
            "answer": cleaned_answer,
            "document_name": document_name
        }

    def _enhance_context(self, context: str, documents: List) -> str:
        if not documents:
            return context
            
        doc = documents[0]
        metadata = getattr(doc, 'metadata', {})
        content = getattr(doc, 'page_content', '')
        
        articles = re.findall(r'Điều \d+[^\.]*', content)[:3]
        doc_name = metadata.get('file_name', 'Không xác định')
        
        enhanced_info = (f"{context}\n\nTHÔNG TIN PHÁP LÝ:\n"
                        f"- Văn bản: {doc_name}\n"
                        f"- Điều khoản: {', '.join(articles) if articles else 'Không tìm thấy điều khoản cụ thể'}")
        
        issuance_match = re.search(r'Ngày ban hành: ([\d/]+)', content)
        effective_match = re.search(r'Ngày hiệu lực: ([\d/]+)', content)
        if issuance_match or effective_match:
            enhanced_info += f"\n- Ban hành: {issuance_match.group(1) if issuance_match else 'Không rõ'}, Hiệu lực: {effective_match.group(1) if effective_match else 'Không rõ'}"
        
        return enhanced_info

    def _clean_content(self, generation: str) -> str:
        if not generation:
            return "Không có thông tin phù hợp"

        text = str(generation)

        # Bỏ các ký tự Markdown thường làm web hiện ra dấu **, *, #, `.
        text = text.replace("**", "").replace("__", "").replace("`", "")
        text = re.sub(r"^\s*\*\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*-\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*#+\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def get_chain(self) -> RunnableSequence:
        return self.chain