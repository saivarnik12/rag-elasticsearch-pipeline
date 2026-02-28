from elasticsearch import Elasticsearch
from indexing.embedder import embed_batch
from config import (
    ELASTICSEARCH_URL, ELASTICSEARCH_API_KEY,
    INDEX_NAME, TOP_K, NUM_CANDIDATES,
    RRF_WINDOW_SIZE, RRF_RANK_CONSTANT
)

es = Elasticsearch(ELASTICSEARCH_URL, api_key=ELASTICSEARCH_API_KEY)


def hybrid_search(query: str, category: str = None, top_k: int = TOP_K) -> list[dict]:
    """
    Hybrid kNN + BM25 search with Reciprocal Rank Fusion (RRF).
    Consistently outperforms either approach alone.
    """
    query_vector = embed_batch([query])[0]

    filter_clause = []
    if category:
        filter_clause = [{'term': {'category': category}}]

    query_body = {
        'sub_searches': [
            # Branch 1: Dense vector kNN
            {
                'query': {
                    'knn': {
                        'field': 'embedding',
                        'query_vector': query_vector,
                        'num_candidates': NUM_CANDIDATES,
                        'filter': filter_clause
                    }
                }
            },
            # Branch 2: BM25 keyword
            {
                'query': {
                    'bool': {
                        'must': [{'match': {'content': query}}],
                        'filter': filter_clause
                    }
                }
            }
        ],
        'rank': {
            'rrf': {
                'window_size': RRF_WINDOW_SIZE,
                'rank_constant': RRF_RANK_CONSTANT
            }
        },
        'size': top_k,
        '_source': ['doc_id', 'title', 'content', 'category']
    }

    response = es.search(index=INDEX_NAME, body=query_body)
    return [hit['_source'] for hit in response['hits']['hits']]


if __name__ == "__main__":
    results = hybrid_search("What are the termination clauses?", category="contracts")
    for i, r in enumerate(results):
        print(f"\n--- Result {i+1}: {r['title']} ---")
        print(r['content'][:200])
