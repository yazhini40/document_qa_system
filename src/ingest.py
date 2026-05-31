import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "documents"
DATA_FOLDER = "data"

def load_pdfs(folder_path):
    all_documents = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            all_documents.extend(documents)
            print(f"Loaded: {filename}")
    return all_documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=77,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings

def store_in_qdrant(chunks, embeddings):
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )
    
    vector_store.add_documents(chunks)
    print(f"Successfully stored {len(chunks)} chunks in Qdrant!")
    return vector_store

def main():
    print("Starting ingestion pipeline...")
    
    documents = load_pdfs(DATA_FOLDER)
    print(f"Total pages loaded: {len(documents)}")
    
    chunks = split_documents(documents)
    
    embeddings = get_embeddings()
    print("Embedding model loaded!")
    
    store_in_qdrant(chunks, embeddings)
    print("Ingestion complete!")

if __name__ == "__main__":
    main()