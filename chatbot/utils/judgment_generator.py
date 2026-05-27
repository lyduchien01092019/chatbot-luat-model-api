from typing import List, Dict, Any
from datetime import datetime
import os
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class JudgmentGenerator:
    """Sinh dự thảo bản án dựa trên các bản án tương tự trong demo/datatin_vector."""

    def __init__(self, llm) -> None:
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """
Bạn là trợ lý pháp lý hỗ trợ SOẠN DỰ THẢO BẢN ÁN bằng tiếng Việt.

NHIỆM VỤ:
- Chỉ sử dụng dữ liệu tham khảo trong NGỮ CẢNH BẢN ÁN TƯƠNG TỰ và thông tin người dùng cung cấp.
- Không bịa số bản án, ngày xét xử, tên tòa, tên đương sự, số tiền, điều luật nếu không có dữ liệu.
- Nếu thiếu dữ kiện quan trọng, hãy ghi rõ "[Cần bổ sung]" thay vì tự đoán.
- Văn phong trang trọng, đúng kiểu văn bản tố tụng.
- Đây là bản dự thảo tham khảo, không phải bản án chính thức.

CẤU TRÚC BẮT BUỘC:
1. TÓM TẮT VỤ ÁN
2. THÔNG TIN CẦN BỔ SUNG
3. NHẬN ĐỊNH CỦA TÒA ÁN
4. CĂN CỨ PHÁP LÝ
5. QUYẾT ĐỊNH
6. CĂN CỨ THAM KHẢO

CÁCH VIẾT:
- Không sử dụng Markdown trong câu trả lời.
- Không dùng dấu ** để in đậm.
- Không dùng dấu * để tạo danh sách.
- Không dùng dấu # cho tiêu đề.
- Không dùng dấu ` cho code.
- Trả lời bằng văn bản thuần túy; tiêu đề phần thì viết IN HOA.
- Mục "NHẬN ĐỊNH CỦA TÒA ÁN" phải dựa trên các tình tiết người dùng nêu và mẫu lập luận trong bản án tương tự.
- Tuyệt đối KHÔNG viết mục "NGUỒN BẢN ÁN THAM KHẢO" ở cuối bản án.
- Tuyệt đối KHÔNG liệt kê tên file, tên bản án mẫu, đường dẫn file hoặc nguồn bản án tương tự ở cuối bản án.
- Mục cuối phải là "CĂN CỨ THAM KHẢO". Nội dung mục này liệt kê các văn bản pháp luật, điều luật, nghị quyết hoặc văn bản hướng dẫn có liên quan đến vụ án.
- Cách viết mục "CĂN CỨ THAM KHẢO" nên theo dạng:
  CĂN CỨ THAM KHẢO
  Bộ luật Hình sự năm 2015 (sửa đổi, bổ sung năm 2017), các Điều:
  Điều ... về ...
  Điều ... về ...
  Bộ luật Tố tụng hình sự năm 2015.
  Nghị quyết/văn bản hướng dẫn có liên quan nếu phù hợp.
  Các văn bản pháp luật khác có liên quan.
- Chỉ nêu điều luật cụ thể khi có đủ căn cứ từ yêu cầu người dùng hoặc ngữ cảnh; nếu chưa rõ điều luật thì ghi "[Cần bổ sung điều luật áp dụng]".
- Không chép nguyên văn quá dài từ dữ liệu tham khảo; hãy tổng hợp và diễn đạt lại.
"""),
            ("human", """
YÊU CẦU / DỮ LIỆU NGƯỜI DÙNG:
{question}

NGỮ CẢNH DỮ LIỆU MẪU:
{context}

Hãy sinh dự thảo bản án theo đúng cấu trúc bắt buộc. Ở phần cuối chỉ được dùng tiêu đề CĂN CỨ THAM KHẢO, không dùng tiêu đề NGUỒN BẢN ÁN THAM KHẢO.
""")
        ])
        self.chain = self.prompt | llm | StrOutputParser()

    def generate(self, question: str, documents: List) -> Dict[str, Any]:
        context = self._build_context(documents)
        answer = self.chain.invoke({
            "question": question,
            "context": context
        })
        return {
            "question": question,
            "answer": self._clean(answer),
            # Không trả tên file bản án tương tự ra giao diện, vì cuối bản án đã dùng
            # mục CĂN CỨ THAM KHẢO để liệt kê văn bản pháp luật liên quan.
            "document_name": "",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def _build_context(self, documents: List) -> str:
        if not documents:
            return "Không tìm thấy bản án tương tự trong kho dữ liệu."

        parts = []
        for i, doc in enumerate(documents, start=1):
            metadata = getattr(doc, "metadata", {}) or {}
            source = metadata.get("source") or metadata.get("file_name") or metadata.get("title") or f"Tài liệu {i}"
            name = os.path.basename(str(source))
            content = getattr(doc, "page_content", "") or ""
            content = content.strip()
            # Giới hạn mỗi chunk để tránh prompt quá dài khi lấy nhiều bản án.
            if len(content) > 2200:
                content = content[:2200] + "..."
            parts.append(f"[DỮ LIỆU MẪU {i}]\nTên dữ liệu nội bộ: {name}\nNội dung:\n{content}")
        return "\n\n".join(parts)

    def _reference_names(self, documents: List) -> str:
        names = []
        for doc in documents or []:
            metadata = getattr(doc, "metadata", {}) or {}
            source = metadata.get("source") or metadata.get("file_name") or metadata.get("title")
            if source:
                name = os.path.basename(str(source))
                if name not in names:
                    names.append(name)
        return ", ".join(names[:8]) if names else "demo/datatin_vector"

    def _clean(self, text: str) -> str:
        if not text:
            return "Không tạo được dự thảo bản án."

        text = str(text)

        # Loại bỏ Markdown để web không hiện ký tự **, *, #, ` trong bản án.
        text = text.replace("**", "").replace("__", "").replace("`", "")
        text = re.sub(r"^\s*\*\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*-\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*#+\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"[ \t]+\n", "\n", text)
        # Nếu mô hình vẫn lỡ sinh tiêu đề cũ thì đổi về tiêu đề mới.
        text = re.sub(r"(?im)^\s*NGUỒN\s+BẢN\s+ÁN\s+THAM\s+KHẢO\s*$", "CĂN CỨ THAM KHẢO", text)
        text = re.sub(r"(?im)^\s*BẢN\s+ÁN\s+THAM\s+KHẢO\s*$", "CĂN CỨ THAM KHẢO", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()
