import json
from typing import List

from google import genai

import os
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", default=None)
client = genai.Client(api_key=GEMINI_API_KEY)

_MODEL = "gemini-embedding-001"
_OUTPUT_DIM = 128
_TASK_TYPE = "CLUSTERING"


def _validate_json(payload: str) -> None:
    try:
        json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("El payload recibido no es un JSON válido.") from exc


def vectorizer_transaction(payload: str) -> List[float]:
    """
    Devuelve la representación vectorial del JSON recibido.
    """
    _validate_json(payload)

    response = client.models.embed_content(
        model=_MODEL,
        contents=[payload],
        config=genai.types.EmbedContentConfig(
            output_dimensionality=_OUTPUT_DIM,
            task_type=_TASK_TYPE,
        ),
    )

    return list(response.embeddings[0].values)
