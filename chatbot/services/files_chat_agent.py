from chatbot.utils.llm import LLM
from chatbot.utils.retriever import Retriever
from chatbot.utils.document_grader import DocumentGrader
from chatbot.utils.answer_generator import AnswerGenerator
from chatbot.utils.no_answer_handler import NoAnswerHandler
from langgraph.graph import END, StateGraph, START
from chatbot.utils.graph_state import GraphState
from typing import Dict, Any
from app.config import settings
import re
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

data_in_path = os.path.join(os.getcwd(), 'demo', 'data_in')

class FilesChatAgent:
    def __init__(self, path_vector_store: str, data_in_path: str = data_in_path, model_api_key: str = None) -> None:
        self.llm = LLM(model_api_key=model_api_key).get_llm(settings.LLM_NAME)
        self.retriever = Retriever(settings.LLM_NAME, model_api_key=model_api_key).set_retriever(path_vector_store, data_in_path)
        self.document_grader = DocumentGrader(self.llm, model_api_key=model_api_key)
        self.answer_generator = AnswerGenerator(self.llm, model_api_key=model_api_key)
        self.no_answer_handler = NoAnswerHandler(self.llm, model_api_key=model_api_key)
        self.data_in_path = data_in_path

    def retrieve(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = self.retriever.get_documents(question, int(settings.NUM_DOC))
        logger.info(f"Retrieved {len(documents)} documents for question: {question}")
        return {"documents": documents, "question": question}

    def grade_documents(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = state["documents"]
        filtered_docs = []
        graded_results = []

        for doc in documents:
            score = self.document_grader.get_chain().invoke({"question": question, "document": doc.page_content})
            
            graded_results.append({
                "document": doc,
                "score": score.binary_score,
                "references": score.references
            })
            if score.binary_score == "yes":
                print(f"---TÀI LIỆU LIÊN QUAN: {doc.metadata.get('file_name', 'Unknown')}---")
                filtered_docs.append(doc)
            else:
                print(f"---TÀI LIỆU KHÔNG LIÊN QUAN: {doc.metadata.get('file_name', 'Unknown')}---")

        return {
            "documents": filtered_docs,
            "question": question,
            "graded_results": graded_results
        }

    def generate(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = state["documents"]
        graded_results = state.get("graded_results", [])
        
        if documents:
            logger.info(f"Document content: {documents[0].page_content}")
        else:
            logger.warning("No documents available to generate answer")
            return self.handle_no_answer(state)

        context_parts = []
        document_name = ""
        
        for result in graded_results:
            if result["score"] == "yes":
                doc = result["document"]
                file_name = doc.metadata.get('file_name', None)
                if not file_name and 'source' in doc.metadata:
                    file_name = doc.metadata['source'].split('/')[-1]
                if not file_name:
                    title_match = re.search(r'Tiêu đề: (.*)', doc.page_content)
                    file_name = title_match.group(1) if title_match else "Không xác định"
                
                context_parts.append(f"Tài liệu: {file_name}")
                context_parts.append(f"Nội dung: {doc.page_content[:500]}...")
                if result["references"]:
                    context_parts.append(f"Tham chiếu: {', '.join(result['references'])}")
                document_name = file_name

        context = "\n".join(context_parts) if context_parts else "Không có tài liệu liên quan"
        logger.info(f"Generated context: {context}")
        
        result = self.answer_generator.generate_answer(
            question=question,
            context=context,
            documents=documents
        )
        
        formatted_result = self.answer_generator.format_answer(
            generation=result["answer"],
            documents=documents
        )
        
        formatted_result["document_name"] = document_name if document_name else formatted_result.get("document_name", "Không xác định")
        formatted_result["question"] = question
        
        logger.info(f"Final result: {formatted_result}")
        return {"generation": formatted_result}

    def decide_to_generate(self, state: GraphState) -> str:
        filtered_documents = state["documents"]
        if not filtered_documents:
            print("---QUYẾT ĐỊNH: KHÔNG CÓ VĂN BẢN LIÊN QUAN---")
            return "no_document"
        else:
            print("---QUYẾT ĐỊNH: TẠO CÂU TRẢ LỜI---")
            return "generate"

    def handle_no_answer(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        generation = self.no_answer_handler.get_chain().invoke({"question": question})
        return {
            "generation": {
                "question": question,
                "answer": generation,
                "document_name": ""
            }
        }

    def get_workflow(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("grade_documents", self.grade_documents)
        workflow.add_node("generate", self.generate)
        workflow.add_node("handle_no_answer", self.handle_no_answer)
        
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self.decide_to_generate,
            {"no_document": "handle_no_answer", "generate": "generate"},
        )
        workflow.add_edge("generate", END)
        workflow.add_edge("handle_no_answer", END)
        
        return workflow