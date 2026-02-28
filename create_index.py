from elasticsearch import Elasticsearch
from config import ELASTICSEARCH_URL, ELASTICSEARCH_API_KEY, INDEX_NAME, EMBEDDING_DIMS

es = Elasticsearch(ELASTICSEARCH_URL, api_key=ELASTICSEARCH_API_KEY)

def create_index():
    mapping = {
        "mappings": {
            "properties": {
                "doc_id":     { "type": "keyword" },
                "title":      { "type": "text", "analyzer": "english" },
                "content":    { "type": "text", "analyzer": "english" },
                "category":   { "type": "keyword" },
                "created_at": { "type": "date" },
                "embedding": {
                    "type": "dense_vector",
                    "dims": EMBEDDING_DIMS,
                    "index": True,
                    "similarity": "cosine",
                    "index_options": {
                        "type": "int8_hnsw",
                        "m": 16,
                        "ef_construction": 200
                    }
                }
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    }

    if es.indices.exists(index=INDEX_NAME):
        print(f"Index '{INDEX_NAME}' already exists.")
        return

    es.indices.create(index=INDEX_NAME, body=mapping)
    print(f"Index '{INDEX_NAME}' created successfully.")

if __name__ == "__main__":
    create_index()
