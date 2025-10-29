import json
from typing import Dict, Iterable, List, Sequence

from rba_plus_system.vectorizer import model as embedding_model


def _to_json_string(transaction: Dict) -> str:
    try:
        return json.dumps(transaction, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("No se pudo serializar la transacción a JSON.") from exc


def _to_json_strings(transactions: Sequence[Dict]) -> List[str]:
    return [_to_json_string(transaction) for transaction in transactions]


def vectorize_transaction(transaction: Dict) -> List[float]:
    payload = _to_json_string(transaction)
    return embedding_model.vectorizer_transaction(payload)


def vectorize_transactions(transactions: Iterable[Dict]) -> List[List[float]]:
    payloads = _to_json_strings(list(transactions))
    return [embedding_model.vectorizer_transaction(payload) for payload in payloads]
