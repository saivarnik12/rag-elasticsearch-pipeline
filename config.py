import os
from dotenv import load_dotenv

load_dotenv()

# Elasticsearch
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "https://localhost:9200")
ELASTICSEARCH_API_KEY = os.getenv("ELASTICSEARCH_API_KEY", "YOUR_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME", "legal-docs")

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_KEY")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS = 1536
LLM_MODEL = "gpt-4o"

# Chunking
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Retrieval
TOP_K = 5
NUM_CANDIDATES = 100
RRF_WINDOW_SIZE = 50
RRF_RANK_CONSTANT = 20

# Generation
TEMPERATURE = 0.1
MAX_TOKENS = 800
