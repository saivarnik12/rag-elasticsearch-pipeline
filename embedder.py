import openai
from elasticsearch import Elasticsearch, helpers
from config import (
    ELASTICSEARCH_URL, ELASTICSEARCH_API_KEY,
    OPENAI_API_KEY, EMBEDDING_MODEL, INDEX_NAME
)

es = Elasticsearch(ELASTICSEARCH_URL, api_key=ELASTICSEARCH_API_KEY)
client = openai.OpenAI(api_key=OPENAI_API_KEY)


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts using OpenAI embedding model."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]


def index_chunks(chunks: list[dict], batch_size: int = 100):
    """
    Batch embed and index chunks into Elasticsearch.
    Disables refresh during indexing for speed, re-enables after.
    """
    # Disable refresh for faster ingestion
    es.indices.put_settings(
        index=INDEX_NAME,
        body={"refresh_interval": "-1"}
    )

    actions = []
    total = len(chunks)

    for i in range(0, total, batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c['content'] for c in batch]
        embeddings = embed_batch(texts)

        for chunk, emb in zip(batch, embeddings):
            actions.append({
                '_index': INDEX_NAME,
                '_source': {
                    'doc_id':    chunk['doc_id'],
                    'content':   chunk['content'],
                    'title':     chunk['title'],
                    'category':  chunk['category'],
                    'embedding': emb
                }
            })

        print(f"Processed {min(i + batch_size, total)}/{total} chunks...")

    helpers.bulk(es, actions)

    # Re-enable refresh
    es.indices.put_settings(
        index=INDEX_NAME,
        body={"refresh_interval": "1s"}
    )
    es.indices.refresh(index=INDEX_NAME)

    print(f"Successfully indexed {len(actions)} chunks.")
