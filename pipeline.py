"""
RAG Pipeline with Elasticsearch as Vector Database
===================================================
End-to-end pipeline: query → embed → hybrid search → generate answer

Blog: https://dev.to/saivarnik/building-a-simple-rag-pipeline-with-elasticsearch-as-a-vector-database-a-practical-guide-with-1co2
Author: Sai Varnik Kammari
Elastic Blogathon 2026
"""

import argparse
from retrieval.hybrid_search import hybrid_search
from generation.generate_answer import generate_answer


def run_pipeline(query: str, category: str = None, top_k: int = 5) -> str:
    """
    Complete RAG pipeline:
    1. Hybrid search (kNN + BM25 with RRF)
    2. Generate grounded answer with GPT-4o
    """
    print(f"\n🔍 Query: {query}")
    print(f"📂 Category filter: {category or 'None'}\n")

    # Step 1: Retrieve relevant chunks
    print("Retrieving relevant chunks...")
    contexts = hybrid_search(query, category=category, top_k=top_k)
    print(f"Found {len(contexts)} relevant chunks.\n")

    # Step 2: Generate answer
    print("Generating answer...")
    answer = generate_answer(query, contexts)

    print("\n" + "="*60)
    print("ANSWER:")
    print("="*60)
    print(answer)
    print("="*60)

    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Pipeline with Elasticsearch")
    parser.add_argument("--query", type=str, required=True, help="Question to answer")
    parser.add_argument("--category", type=str, default=None, help="Filter by document category")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    args = parser.parse_args()

    run_pipeline(args.query, args.category, args.top_k)
