import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from ingestion.service_manager import ServiceManager
from langchain_community.vectorstores import FAISS

class Ingestion:
    """
    Lớp thực hiện quá trình ingest dữ liệu từ các tệp văn bản vào vector store.
    """

    def __init__(self, embedding_model_name: str):
        """
        Khởi tạo Ingestion với mô hình embedding cụ thể.

        Args:
            embedding_model_name (str): Tên của mô hình embedding được sử dụng.
        """
        self.chunk_size = 2000
        self.chunk_overlap = self.chunk_size * 0.2
        self.embedding_model = ServiceManager().get_embedding_model(embedding_model_name)

    def ingestion_folder(self, path_input_folder: str, path_vector_store: str):
        """
        Đọc tất cả các tệp văn bản trong thư mục, xử lý và lưu vào vector store.

        Args:
            path_input_folder (str): Đường dẫn đến thư mục hoặc danh sách thư mục chứa tệp văn bản.
            path_vector_store (str): Đường dẫn để lưu trữ vector store.
        """
        all_docs = []
        input_folders = [path_input_folder] if os.path.isdir(path_input_folder) else path_input_folder.split(",")
        
        for folder in input_folders:
            if not os.path.isdir(folder):
                continue
            for root, dirs, files in os.walk(folder):
                for file in files:
                    if file.endswith("txt"):
                        file_path = os.path.join(root, file)
                        docs = self.process_txt(file_path, self.chunk_size)
                        all_docs.extend(docs)

        vectorstore = FAISS.from_documents(all_docs, self.embedding_model)
        vectorstore.save_local(path_vector_store)

    def process_txt(self, path_file: str, chunk_size: int):
        """
        Xử lý tệp văn bản, chia nhỏ thành các đoạn văn bản có kích thước phù hợp.

        Args:
            path_file (str): Đường dẫn đến tệp văn bản cần xử lý.
            chunk_size (int): Kích thước tối đa của một đoạn văn bản.

        Returns:
            list: Danh sách các đoạn văn bản đã được xử lý.
        """
        documents = TextLoader(path_file, encoding="utf8")

        text_splitter = RecursiveCharacterTextSplitter(
            separators=[
                "\n\n",
                "\n",
                " ",
                ".",
                ",",
                "\u200b",
                "\uff0c",
                "\u3001",
                "\uff0e",
                "\u3002",
                "",
            ],
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        docs = documents.load_and_split(text_splitter=text_splitter)

        for idx, text in enumerate(docs):
            docs[idx].metadata["file_name"] = os.path.basename(path_file)
            docs[idx].metadata["chunk_size"] = chunk_size

        return docs