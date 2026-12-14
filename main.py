from enum import StrEnum
import os
from pathlib import Path

from google import genai
from google.genai import types

from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.environ['GEMINI_API_KEY']) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS
            )
        )
    return [embedding.values for embedding in response.embeddings]




def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    path_texts = [path.read_text() for path in paths]

