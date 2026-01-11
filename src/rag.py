import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def setup_rag(file_path: str):
    """
    Initializes the RAG system by loading the knowledge base,
    splitting it, and creating a vector store retriever.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Knowledge base file not found at: {file_path}")

    loader = TextLoader(file_path, encoding='utf-8')
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    # Initialize Vector Store
    # Using local embeddings (sentence-transformers) - NO API LIMITS
    persist_dir = "chroma_db_hf"
    
    embedding_func = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(persist_dir):
        # Load existing
        vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embedding_func)
    else:
        # Create new
        vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=embedding_func,
            persist_directory=persist_dir
        )
    
    return vectorstore.as_retriever()
