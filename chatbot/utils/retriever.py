from langchain_community.vectorstores import FAISS
from ingestion.service_manager import ServiceManager
import os
from langchain.docstore.document import Document
from typing import List
from langchain_community.document_loaders import DirectoryLoader

class Retriever:
    """
    Lớp khởi tạo embedding_model và lấy documents.
    """
    def __init__(self, embedding_model_name: str, faiss_fetch_k: int = 20, model_api_key: str = None):
        self.faiss_fetch_k = faiss_fetch_k
        print(f"🔄 Đang khởi tạo embedding model: {embedding_model_name}")
        self.embedding_model = ServiceManager(model_api_key=model_api_key).get_embedding_model(embedding_model_name)
        if self.embedding_model is None:
            print("❌ Embedding model không được khởi tạo.")
            raise ValueError("Không thể khởi tạo embedding model")
        print("✅ Đã khởi tạo embedding model thành công")
        self.retriever = None

    def set_retriever(self, path_vector_store: str, data_in_path: str = "data_in") -> 'Retriever':
        try:
            if not hasattr(self.embedding_model, 'embed_documents'):
                raise ValueError("Embedding model không hợp lệ")
            
            faiss_files = ['index.faiss', 'index.pkl']
            if all(os.path.exists(os.path.join(path_vector_store, f)) for f in faiss_files):
                print("🔍 Đang tải vector store...")
                self.retriever = FAISS.load_local(
                    path_vector_store,
                    self.embedding_model,
                    allow_dangerous_deserialization=True
                )
                print("✅ Vector store đã được tải thành công")
            else:
                print("⚠️ Vector store không tồn tại, đang tạo mới từ dữ liệu trong data_in...")
                loader = DirectoryLoader(data_in_path, glob="**/*.txt", recursive=True)
                documents = loader.load()
                if not documents:
                    print("❌ Không tìm thấy tài liệu .txt nào trong data_in hoặc các thư mục con.")
                    self.retriever = None
                else:
                    print(f"📄 Đang tạo index từ {len(documents)} documents...")
                    self.retriever = FAISS.from_documents(documents, self.embedding_model)
                    os.makedirs(path_vector_store, exist_ok=True)
                    self.retriever.save_local(path_vector_store)
                    print(f"💾 Đã lưu vector store tại {path_vector_store}")
            return self
        except Exception as e:
            print(f"❌ Lỗi khi thiết lập retriever: {str(e)}")
            self.retriever = None
            raise

    def get_as_retriever(self):
        return self.retriever.as_retriever() if self.retriever else None

    def get_documents(self, query: str, num_doc: int = 5) -> List[Document]:
        if not self.retriever:
            print("❌ Retriever chưa được khởi tạo hoặc không hợp lệ.")
            return []
        try:
            print(f"🔎 Đang tìm kiếm: '{query}'...")
            docs = self.retriever.similarity_search(query, k=num_doc, fetch_k=self.faiss_fetch_k)
            print(f"✅ Tìm thấy {len(docs)} kết quả")
            return docs
        except Exception as e:
            print(f"❌ Lỗi khi tìm kiếm tài liệu: {str(e)}")
            return []