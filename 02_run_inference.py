import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from pymilvus import Collection
from pymilvus.exceptions import MilvusException

from rba_plus_system import vectorizer as v
from rba_plus_system import milvus_connector as m

# --- Lógica de Decisión (Basada en tu documento) ---
UMBRAL_CONFIANZA = 0.5

logger = logging.getLogger("rba_inference_api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="RBA+ Inference API",
    description="API para procesar transacciones con el motor RBA+ respaldado por Milvus.",
    version="1.0.0",
)

preprocessor = None
collection: Optional[Collection] = None
startup_error: Optional[Exception] = None


class InferenceRequest(BaseModel):
    account_hash: str = Field(..., alias="accountHash")
    amount: float
    currency: str
    merchant_category: str
    user_ip_country: str
    time_of_day: str
    device_type: str
    billing_address_match: bool

    model_config = ConfigDict(populate_by_name=True, extra="allow")


class DecisionResponse(BaseModel):
    account_hash: str = Field(..., alias="accountHash")
    decision: str
    distance: Optional[float] = None
    centroid_type: Optional[str] = Field(None, alias="centroidType")
    message: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)


def tomar_decision(hit) -> Dict[str, Optional[Any]]:
    """Aplica la lógica de negocio RBA+ al resultado de Milvus."""
    if not hit:
        logger.warning("No se encontraron centroides para este cliente.")
        return {
            "decision": "DESAFIAR",
            "distance": None,
            "centroidType": None,
            "message": "No se encontraron centroides para este cliente.",
        }

    distancia = hit.distance
    tipo_centroide = hit.entity.get("type")

    logger.info(
        "Centroide mas cercano encontrado - id=%s tipo=%s distancia=%.4f",
        hit.id,
        tipo_centroide,
        distancia,
    )

    if tipo_centroide == "fraud_centroid":
        return {
            "decision": "DESAFIAR",
            "distance": distancia,
            "centroidType": tipo_centroide,
            "message": "Patron de fraude conocido.",
        }

    if tipo_centroide == "safe_centroid":
        if distancia <= UMBRAL_CONFIANZA:
            return {
                "decision": "CONFIABLE",
                "distance": distancia,
                "centroidType": tipo_centroide,
                "message": "Comportamiento normal.",
            }
        return {
            "decision": "DESAFIAR",
            "distance": distancia,
            "centroidType": tipo_centroide,
            "message": "Anomalia detectada, no coincide con patrones seguros.",
        }

    return {
        "decision": "DESAFIAR",
        "distance": distancia,
        "centroidType": tipo_centroide,
        "message": "Tipo de centroide desconocido.",
    }


def process_transaction(account_hash: str, tx_json: Dict[str, Any]) -> Dict[str, Optional[Any]]:
    """Ejecuta todo el flujo de inferencia para una transacción."""
    if preprocessor is None or collection is None:
        raise RuntimeError(
            "Servicio no inicializado. Ejecuta 01_train_and_insert.py y reinicia la API."
        )

    vector_v_new = v.vectorize_transaction(preprocessor, tx_json)
    logger.info("Vector generado para %s con dimension %d", account_hash, len(vector_v_new))

    hits = m.search_silueta(collection, vector_v_new, account_hash)
    top_hit = None
    if hits is not None and len(hits) > 0:
        top_hit = hits[0]

    decision_data = tomar_decision(top_hit)
    decision_data["accountHash"] = account_hash
    return decision_data


@app.on_event("startup")
def startup_event() -> None:
    """Inicializa vectorizador y conexión a Milvus una sola vez."""
    global preprocessor, collection, startup_error
    startup_error = None

    try:
        preprocessor = v.load_preprocessor()
        logger.info("Preprocesador cargado correctamente.")
    except FileNotFoundError as exc:
        startup_error = exc
        logger.error(
            "No se encontró el preprocesador. Ejecuta 01_train_and_insert.py antes de iniciar la API."
        )
        return

    try:
        m.connect_to_milvus()
        loaded_collection = Collection(name=m.COLLECTION_NAME)
        loaded_collection.load()
        collection = loaded_collection
        logger.info("Colección %s cargada en memoria.", m.COLLECTION_NAME)
    except MilvusException as exc:
        startup_error = exc
        logger.error("Error inicializando Milvus: %s", exc)
    except Exception as exc:
        startup_error = exc
        logger.exception("Error inesperado inicializando la API")


@app.get("/health", response_model=Dict[str, Optional[str]])
def health() -> Dict[str, Optional[str]]:
    status = "ready" if startup_error is None else "error"
    error_message = None if startup_error is None else str(startup_error)
    return {"status": status, "error": error_message}


@app.post("/inference", response_model=DecisionResponse)
def inference(request: InferenceRequest) -> DecisionResponse:
    if startup_error is not None:
        raise HTTPException(
            status_code=500,
            detail=(
                "API no inicializada: "
                "ejecuta 01_train_and_insert.py y verifica la conexión a Milvus."
            ),
        )

    account_hash = request.account_hash
    tx_json = request.dict(exclude={"account_hash"})

    try:
        decision_data = process_transaction(account_hash, tx_json)
        return DecisionResponse(**decision_data)
    except MilvusException as exc:
        logger.error("Error durante la consulta a Milvus: %s", exc)
        raise HTTPException(status_code=500, detail=f"Error consultando Milvus: {exc}")
    except RuntimeError as exc:
        logger.error("Servicio no inicializado: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.exception("Error inesperado procesando la transacción")
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("02_run_inference:app", host="0.0.0.0", port=8000)
