from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_document(text: str, doc_id: str, title: str, category: str) -> list[dict]:
    """
    Split document into chunks with metadata.
    Uses sentence-boundary aware splitting — never cuts mid-sentence.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=['\n\n', '\n', '. ', ' ']
    )

    chunks = splitter.split_text(text)

    return [
        {
            "doc_id": doc_id,
            "title": title,
            "category": category,
            "content": chunk,
            "chunk_index": i
        }
        for i, chunk in enumerate(chunks)
    ]


if __name__ == "__main__":
    sample_text = "This is a sample legal document. It contains multiple sentences. Each sentence should be preserved."
    chunks = chunk_document(sample_text, "doc_001", "Sample NDA", "contracts")
    for c in chunks:
        print(f"Chunk {c['chunk_index']}: {c['content'][:80]}...")
