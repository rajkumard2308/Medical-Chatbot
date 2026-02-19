from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

# Step1 : Load Raw PDFs
data_path = "data/"
def load_pdf_files(path):

    # Convert to absolute path (safer)
    abs_path = os.path.abspath(path)

    # Check if folder exists
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Directory not found: {abs_path}")

    loader = DirectoryLoader(abs_path,glob='*.pdf',loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

documents = load_pdf_files(data_path)
# print("Length of PDF Pages: ", len(documents))

# Step2: Create Chunks
def split_text(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    text_chunks = text_splitter.split_documents(text)
    return text_chunks

text_chunks = split_text(documents)
# print("Length of Text Chunks", len(text_chunks))

# Step3: Create Vector Embbedings
def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(model_name= "sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model

embedding_model = get_embedding_model()

# Step4: Store Embedding in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"
os.makedirs(DB_FAISS_PATH, exist_ok=True)

db = FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)
