import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.retrievers import BM25Retriever
from qdrant_client import QdrantClient
from flashrank import Ranker, RerankRequest
from groq import Groq

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "documents"

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings

def get_vector_store(embeddings):
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )
    return vector_store

def semantic_search(vector_store, query, k=10):
    results = vector_store.similarity_search(query, k=k)
    return results

def bm25_search(all_chunks, query, k=10):
    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = k
    results = bm25_retriever.invoke(query)
    return results

def reciprocal_rank_fusion(semantic_results, bm25_results, k=60):
    scores = {}
    
    for rank, doc in enumerate(semantic_results):
        doc_id = doc.page_content
        if doc_id not in scores:
            scores[doc_id] = {"score": 0, "doc": doc}
        scores[doc_id]["score"] += 1 / (k + rank + 1)
    
    for rank, doc in enumerate(bm25_results):
        doc_id = doc.page_content
        if doc_id not in scores:
            scores[doc_id] = {"score": 0, "doc": doc}
        scores[doc_id]["score"] += 1 / (k + rank + 1)
    
    sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in sorted_results]

def rerank(query, documents, top_n=5):
    ranker = Ranker()
    passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(documents)]
    rerank_request = RerankRequest(query=query, passages=passages)
    results = ranker.rerank(rerank_request)
    top_results = results[:top_n]
    top_docs = [documents[r["id"]] for r in top_results]
    return top_docs

def get_answer(query, relevant_docs):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    context = ""
    for i, doc in enumerate(relevant_docs):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        context += f"[{i+1}] From {source}, page {page}:\n{doc.page_content}\n\n"
    
    prompt = f"""You are a helpful assistant. Answer the user's question based only on the provided context. 
At the end of your answer, cite which documents you used by mentioning the source filename and page number.

Context:
{context}

Question: {query}

Answer:"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    
    return response.choices[0].message.content

def answer_question(query):
    print(f"\nQuestion: {query}")
    print("Searching...")
    
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    
    all_chunks = vector_store.similarity_search("", k=1000)
    
    semantic_results = semantic_search(vector_store, query, k=10)
    print(f"Semantic search found: {len(semantic_results)} chunks")
    
    bm25_results = bm25_search(all_chunks, query, k=10)
    print(f"BM25 search found: {len(bm25_results)} chunks")
    
    fused_results = reciprocal_rank_fusion(semantic_results, bm25_results)
    print(f"After RRF fusion: {len(fused_results)} chunks")
    
    reranked_docs = rerank(query, fused_results, top_n=5)
    print(f"After reranking: {len(reranked_docs)} final chunks")
    
    print("Generating answer...")
    answer = get_answer(query, reranked_docs)
    
    return answer