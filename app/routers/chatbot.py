from fastapi import APIRouter, Depends, HTTPException, Form
from chatbot.services.files_chat_agent import FilesChatAgent
from chatbot.utils.retriever import Retriever
from chatbot.utils.llm import LLM
from chatbot.utils.judgment_generator import JudgmentGenerator
from app.config import settings
from ingestion.ingestion import Ingestion
from app.security.security import get_api_key
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chatbot", tags=["chatbot"])

@router.post(
    "/chatbot-datadb/",
    summary="Nhập dữ liệu vào kho vector",
    description="Nhập dữ liệu từ một thư mục được chỉ định vào kho vector để sử dụng trong các truy vấn chatbot. Yêu cầu xác thực bằng khóa API.",
    responses={
        200: {
            "description": "Phản hồi thành công",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "message": "Dữ liệu đã được nhập thành công",
                        "vector_store": "demo/data_vector"
                    }
                }
            }
        },
        401: {
            "description": "Không được phép",
            "content": {
                "application/json": {
                    "example": {"detail": "Khóa API không hợp lệ"}
                }
            }
        },
        500: {
            "description": "Lỗi máy chủ nội bộ",
            "content": {
                "application/json": {
                    "example": {"detail": "Lỗi khi nhập dữ liệu: [thông báo lỗi]"}
                }
            }
        }
    }
)
async def chatbot_datadb(
    api_key: str = Depends(get_api_key),
    question: str = Form("", description="Câu hỏi tùy chọn (không được sử dụng trong endpoint này)"),
):
    """
    Nhập dữ liệu từ thư mục vào kho vector.

    Endpoint này xử lý dữ liệu từ thư mục đầu vào (`demo/data_in`) và lưu trữ vào kho vector (`demo/data_vector`)
    để sử dụng trong các truy vấn chatbot. Tham số `question` được bao gồm để đảm bảo tương thích nhưng không được sử dụng.

    Args:
        api_key (str): Khóa API để xác thực (cung cấp qua tiêu đề `API-Key`).
        question (str, optional): Câu hỏi tùy chọn (mặc định: ""). Không được sử dụng trong endpoint này.

    Returns:
        dict: Đối tượng JSON chứa:
            - status (str): Trạng thái của thao tác ("success").
            - message (str): Thông báo xác nhận.
            - vector_store (str): Đường dẫn đến kho vector.

    Raises:
        HTTPException:
            - 401 nếu khóa API không hợp lệ.
            - 500 nếu xảy ra lỗi trong quá trình nhập dữ liệu.
    """
    try:
        Ingestion("openai").ingestion_folder(
            path_input_folder="demo/data_in",
            path_vector_store="demo/data_vector",
        )
        return {
            "status": "success",
            "message": "Dữ liệu đã được nhập thành công",
            "vector_store": "demo/data_vector"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post(
    "/chatbot-demo/",
    summary="Trò chuyện với chatbot mặc định",
    description="Xử lý một câu hỏi bằng mô hình chatbot được cấu hình sẵn và kho vector. Yêu cầu xác thực bằng khóa API.",
    responses={
        200: {
            "description": "Phản hồi thành công",
            "content": {
                "application/json": {
                    "example": {
                        "question": "Luật giao thông mới nhất là gì?",
                        "answer": "Luật Giao thông đường bộ 2008, sửa đổi 2023...",
                        "document_name": "Luat_Giao_Thong_2023.pdf"
                    }
                }
            }
        },
        400: {
            "description": "Yêu cầu không hợp lệ",
            "content": {
                "application/json": {
                    "example": {"detail": "Câu hỏi không được để trống"}
                }
            }
        },
        401: {
            "description": "Không được phép",
            "content": {
                "application/json": {
                    "example": {"detail": "Khóa API không hợp lệ"}
                }
            }
        },
        500: {
            "description": "Lỗi máy chủ nội bộ",
            "content": {
                "application/json": {
                    "example": {"detail": "Lỗi khi xử lý yêu cầu: [thông báo lỗi]"}
                }
            }
        }
    }
)
async def chatbot_demo(
    api_key: str = Depends(get_api_key),
    question: str = Form("", description="Câu hỏi mà chatbot sẽ trả lời"),
):
    """
    Xử lý câu hỏi bằng mô hình chatbot mặc định.

    Endpoint này sử dụng mô hình OpenAI được cấu hình sẵn và kho vector (`demo/data_vector`) để trả lời câu hỏi được cung cấp.
    Câu hỏi là bắt buộc và không được để trống.

    Args:
        api_key (str): Khóa API để xác thực (cung cấp qua tiêu đề `API-Key`).
        question (str, optional): Câu hỏi cần trả lời (mặc định: ""). Phải không rỗng.

    Returns:
        dict: Đối tượng JSON chứa:
            - question (str): Câu hỏi đầu vào.
            - answer (str): Câu trả lời của chatbot.
            - document_name (str): Tên tài liệu tham chiếu (nếu có).

    Raises:
        HTTPException:
            - 400 nếu câu hỏi để trống.
            - 401 nếu khóa API không hợp lệ.
            - 500 nếu xảy ra lỗi trong quá trình xử lý.
    """
    try:
        if not question.strip():
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")
        
        settings.LLM_NAME = "openai"
        
        chat_result = FilesChatAgent("demo/data_vector").get_workflow().compile().invoke(
            input={"question": question}
        )

        generation = chat_result.get("generation", {})
        
        if not generation:
            return {
                "question": question,
                "answer": "Không tìm thấy thông tin phù hợp",
                "document_name": ""
            }
        
        return {
            "question": generation.get("question", question),
            "answer": generation.get("answer", "Không tìm thấy thông tin phù hợp"),
            "document_name": generation.get("document_name", "")
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi xử lý yêu cầu: {str(e)}"
        )

@router.post(
    "/chatbot-model/",
    summary="Cấu hình và trò chuyện với mô hình tùy chỉnh",
    description="Cấu hình mô hình chatbot (OpenAI hoặc Gemini) với khóa API cụ thể và tùy chọn xử lý một câu hỏi. Yêu cầu xác thực bằng khóa API.",
    responses={
        200: {
            "description": "Phản hồi thành công",
            "content": {
                "application/json": {
                    "examples": {
                        "with_question": {
                            "summary": "Phản hồi với câu hỏi",
                            "value": {
                                "question": "Luật giao thông mới nhất là gì?",
                                "answer": "Luật Giao thông đường bộ 2008, sửa đổi 2023...",
                                "document_name": "Luat_Giao_Thong_2023.pdf",
                                "message": "Đã cấu hình mô hình openai với tên gpt-4o-mini thành công"
                            }
                        },
                        "without_question": {
                            "summary": "Phản hồi không có câu hỏi",
                            "value": {
                                "message": "Đã cấu hình mô hình openai với tên gpt-4o-mini thành công",
                                "model": "openai",
                                "llm_name": "gpt-4o-mini"
                            }
                        }
                    }
                }
            }
        },
        400: {
            "description": "Yêu cầu không hợp lệ",
            "content": {
                "application/json": {
                    "examples": {
                        "invalid_model": {
                            "summary": "Mô hình không hợp lệ",
                            "value": {"detail": "Mô hình [model] không được hỗ trợ, mặc định sử dụng OpenAI"}
                        },
                        "empty_llm_name": {
                            "summary": "Tên mô hình trống",
                            "value": {"detail": "Tên mô hình cụ thể không được để trống"}
                        },
                        "empty_api_key": {
                            "summary": "Khóa API trống",
                            "value": {"detail": "Khóa API không được để trống"}
                        },
                        "config_error": {
                            "summary": "Lỗi cấu hình",
                            "value": {"detail": "Lỗi khi kiểm tra cấu hình: [thông báo lỗi]"}
                        }
                    }
                }
            }
        },
        401: {
            "description": "Không được phép",
            "content": {
                "application/json": {
                    "example": {"detail": "Khóa API không hợp lệ"}
                }
            }
        },
        422: {
            "description": "Lỗi xác thực dữ liệu",
            "content": {
                "application/json": {
                    "example": {
                        "detail": [
                            {
                                "loc": ["body", "llm_name"],
                                "msg": "Trường bắt buộc",
                                "type": "value_error.missing"
                            },
                            {
                                "loc": ["body", "model_api_key"],
                                "msg": "Trường bắt buộc",
                                "type": "value_error.missing"
                            }
                        ]
                    }
                }
            }
        },
        500: {
            "description": "Lỗi máy chủ nội bộ",
            "content": {
                "application/json": {
                    "example": {"detail": "Lỗi khi xử lý yêu cầu: [thông báo lỗi]"}
                }
            }
        }
    }
)
async def chatbot_model(
    api_key: str = Depends(get_api_key),
    model: str = Form("openai", description="Nhà cung cấp mô hình (openai hoặc gemini, mặc định: openai)"),
    llm_name: str = Form(..., description="Tên mô hình cụ thể (ví dụ: gpt-4o-mini cho OpenAI, gemini-pro cho Gemini). Bắt buộc"),
    model_api_key: str = Form(..., description="Khóa API cho nhà cung cấp mô hình. Bắt buộc"),
    question: str = Form(None, description="Câu hỏi tùy chọn mà chatbot sẽ trả lời"),
):
    """
    Cấu hình mô hình chatbot và tùy chọn xử lý câu hỏi.

    Endpoint này cấu hình chatbot với nhà cung cấp mô hình (OpenAI hoặc Gemini), tên mô hình cụ thể, và khóa API.
    Nếu cung cấp câu hỏi, nó sẽ xử lý câu hỏi bằng mô hình đã cấu hình và kho vector (`demo/data_vector`).

    Args:
        api_key (str): Khóa API để xác thực (cung cấp qua tiêu đề `API-Key`).
        model (str, optional): Nhà cung cấp mô hình (openai hoặc gemini, mặc định: openai).
        llm_name (str): Tên mô hình cụ thể (ví dụ: gpt-4o-mini, gemini-pro). Bắt buộc.
        model_api_key (str): Khóa API cho nhà cung cấp mô hình. Bắt buộc.
        question (str, optional): Câu hỏi cần trả lời (mặc định: None).

    Returns:
        dict: Đối tượng JSON chứa:
            - Nếu có câu hỏi:
                - question (str): Câu hỏi đầu vào.
                - answer (str): Câu trả lời của chatbot.
                - document_name (str): Tên tài liệu tham chiếu (nếu có).
                - message (str): Thông báo cấu hình thành công.
            - Nếu không có câu hỏi:
                - message (str): Thông báo cấu hình thành công.
                - model (str): Nhà cung cấp mô hình đã cấu hình.
                - llm_name (str): Tên mô hình đã cấu hình.

    Raises:
        HTTPException:
            - 400 nếu mô hình không được hỗ trợ, llm_name hoặc model_api_key trống, hoặc cấu hình thất bại.
            - 401 nếu khóa API không hợp lệ.
            - 422 nếu thiếu các trường bắt buộc (llm_name, model_api_key).
            - 500 nếu xảy ra lỗi trong quá trình xử lý.
    """
    try:
        model = model.lower()
        if model not in ["openai", "gemini"]:
            logger.warning(f"Mô hình {model} không được hỗ trợ, mặc định sử dụng OpenAI")
            model = "openai"

        if not llm_name.strip():
            logger.error("Tên mô hình cụ thể (llm_name) không được để trống")
            raise HTTPException(status_code=400, detail="Tên mô hình cụ thể không được để trống")

        if not model_api_key.strip():
            logger.error("Khóa API không được để trống")
            raise HTTPException(status_code=400, detail="Khóa API không được để trống")

        logger.info(f"Mô hình được chọn: {model}, Tên mô hình: {llm_name}")

        # Cập nhật settings động
        settings.LLM_NAME = model
        if model == "openai":
            settings.OPENAI_LLM = llm_name
        elif model == "gemini":
            settings.GOOGLE_LLM = llm_name
        logger.info(f"Đã cập nhật: LLM_NAME={settings.LLM_NAME}, {'OPENAI_LLM' if model == 'openai' else 'GOOGLE_LLM'}={llm_name}")

        # Kiểm tra cấu hình mô hình
        try:
            FilesChatAgent("demo/data_vector", model_api_key=model_api_key)
            logger.info("Cấu hình mô hình thành công")
            message = f"Đã cấu hình mô hình {model} với tên {llm_name} thành công"
        except Exception as e:
            logger.error(f"Lỗi khi kiểm tra cấu hình: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Lỗi khi kiểm tra cấu hình: {str(e)}")

        # Xử lý câu hỏi nếu có
        if question and question.strip():
            chat_agent = FilesChatAgent("demo/data_vector", model_api_key=model_api_key)
            chat_result = chat_agent.get_workflow().compile().invoke(
                input={"question": question}
            )

            generation = chat_result.get("generation", {})

            if "error" in chat_result:
                logger.error(f"Lỗi từ Retriever: {chat_result['error']}")
                raise HTTPException(status_code=500, detail=f"Lỗi khi tìm kiếm tài liệu: {chat_result['error']}")

            if not generation:
                logger.warning("Không tìm thấy thông tin phù hợp cho câu hỏi")
                return {
                    "question": question,
                    "answer": "Không tìm thấy thông tin phù hợp",
                    "document_name": ""
                }

            logger.info("Trả về kết quả thành công")
            return {
                "question": generation.get("question", question),
                "answer": generation.get("answer", "Không tìm thấy thông tin phù hợp"),
                "document_name": generation.get("document_name", ""),
                "message": message
            }

        return {
            "message": message,
            "model": model,
            "llm_name": llm_name
        }

    except Exception as e:
        logger.error(f"Lỗi khi xử lý yêu cầu: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi xử lý yêu cầu: {str(e)}"
        )


@router.post(
    "/generate-judgment/",
    summary="Sinh dự thảo bản án từ kho demo/datatin_vector",
    description=(
        "Tìm các bản án tương tự trong demo/datatin_vector bằng local embedding "
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, sau đó dùng LLM được admin chọn "
        "để sinh dự thảo bản án theo dữ liệu người dùng cung cấp."
    ),
)
async def generate_judgment(
    api_key: str = Depends(get_api_key),
    model: str = Form("openai", description="Nhà cung cấp LLM để sinh bản án: openai hoặc gemini"),
    llm_name: str = Form(..., description="Tên model LLM"),
    model_api_key: str = Form(..., description="API key của LLM"),
    question: str = Form(..., description="Thông tin vụ án/yêu cầu sinh bản án"),
    num_doc: int = Form(6, description="Số đoạn bản án tương tự cần lấy từ datatin_vector"),
):
    """
    Sinh dự thảo bản án.

    Lưu ý kỹ thuật:
    - demo/data_vector có thể dùng embedding 1536 chiều.
    - demo/datatin_vector của bạn được build bằng local embedding 384 chiều.
    - Endpoint này luôn dùng Retriever('local') để search demo/datatin_vector,
      tránh lỗi dimension mismatch khi dùng OpenAI/Gemini embedding.
    """
    try:
        if not question or not question.strip():
            raise HTTPException(status_code=400, detail="Vui lòng nhập dữ liệu vụ án để tạo bản án")

        model = (model or "openai").lower()
        if model not in ["openai", "gemini"]:
            model = "openai"

        if not llm_name or not llm_name.strip():
            raise HTTPException(status_code=400, detail="Tên mô hình LLM không được để trống")
        if not model_api_key or not model_api_key.strip():
            raise HTTPException(status_code=400, detail="API key của mô hình không được để trống")

        settings.LLM_NAME = model
        if model == "openai":
            settings.OPENAI_LLM = llm_name
        else:
            settings.GOOGLE_LLM = llm_name

        vector_path = getattr(settings, "JUDGMENT_VECTOR_PATH", "demo/datatin_vector")
        logger.info(f"Generate judgment using vector_path={vector_path}, local embedding, LLM={model}/{llm_name}")

        # Quan trọng: luôn dùng local embedding để đọc demo/datatin_vector 384 chiều.
        retriever = Retriever("local", faiss_fetch_k=max(int(num_doc) * 4, 20)).set_retriever(vector_path)
        documents = retriever.get_documents(question, num_doc=max(1, int(num_doc)))

        llm = LLM(model_api_key=model_api_key, temperature=0.15, max_tokens=8192).get_llm(model)
        generator = JudgmentGenerator(llm)
        result = generator.generate(question=question, documents=documents)

        return {
            "question": result.get("question", question),
            "answer": result.get("answer", "Không tạo được dự thảo bản án"),
            "document_name": result.get("document_name", "demo/datatin_vector"),
            "vector_store": vector_path,
            "embedding_model": getattr(settings, "LOCAL_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            "num_references": len(documents),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Lỗi khi sinh bản án: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Lỗi khi sinh bản án: {str(e)}")

