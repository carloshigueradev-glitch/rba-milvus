import logging
from time import perf_counter
from typing import Any, Dict, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from pymilvus import Collection
from pymilvus.exceptions import MilvusException

from rba_plus_system import processor_transaction as v
from rba_plus_system import milvus_connector as m
from rba_plus_system.threshold_manager import ThresholdManager

# --- Configuración de Umbrales Adaptativos ---
# Si False, usa umbrales globales fijos (anterior UMBRAL_CONFIANZA=0.5)
# Si True, usa umbrales adaptativos por account_hash basados en entrenamiento
USE_ADAPTIVE_THRESHOLDS = True
UMBRAL_CONFIANZA_GLOBAL = 0.5  # Fallback si no hay umbrales adaptativos

logger = logging.getLogger("rba_inference_api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="RBA+ Inference API",
    description="API para procesar transacciones con el motor RBA+ respaldado por Milvus.",
    version="1.0.0",
)

collection: Optional[Collection] = None
threshold_manager: Optional[ThresholdManager] = None
startup_error: Optional[Exception] = None


@app.middleware("http")
async def log_request_duration(request, call_next):
    start_time = perf_counter()
    response = await call_next(request)
    duration = perf_counter() - start_time
    logger.info(
        "Solicitud %s %s completada en %.4f segundos",
        request.method,
        request.url.path,
        duration,
    )
    return response


class InferenceRequest(BaseModel):
    account_hash: str = Field(..., alias="accountHash")
    manager: Optional[str] = None
    merchant: Optional[str] = None
    acquirer_bin: Optional[Union[int, str]] = None
    merchant_mcc: Optional[float] = None
    server_tx_id: Optional[str] = Field(None, alias="serverTxId")
    date: Optional[str] = None
    account_brand: Optional[str] = None
    account_bin: Optional[Union[int, str]] = None
    protocol_version: Optional[str] = None
    device_channel: Optional[str] = None
    amount: Optional[float] = None
    authentication_status: Optional[str] = None
    eci: Optional[str] = None
    browser_ip: Optional[str] = None
    browser_java_enabled: Optional[bool] = None
    browser_language: Optional[str] = None
    browser_screen_height: Optional[float] = None
    browser_screen_width: Optional[float] = None
    browser_tz: Optional[float] = None
    browser_user_agent: Optional[str] = None
    browser_javascript_enabled: Optional[bool] = None
    merchant_country_alfa3: Optional[str] = None
    currency_alfa3_code: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True, extra="allow")


class DecisionResponse(BaseModel):
    account_hash: str = Field(..., alias="accountHash")
    decision: str
    distance: Optional[float] = None
    centroid_type: Optional[str] = Field(None, alias="centroidType")
    message: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)


def tomar_decision(hit, account_hash: str, threshold_manager: Optional[ThresholdManager] = None) -> Dict[str, Optional[Any]]:
    """
    Aplica la lógica de negocio RBA+ al resultado de Milvus.
    
    Usa umbrales adaptativos si están disponibles, fallback a umbral global.
    """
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

    # Si usa umbrales adaptativos y hay ThresholdManager
    if USE_ADAPTIVE_THRESHOLDS and threshold_manager:
        result = threshold_manager.decide_with_adaptive_thresholds(
            distance=distancia,
            account_hash=account_hash,
            centroid_type=tipo_centroide
        )
        
        return {
            "decision": result["decision"],
            "distance": distancia,
            "centroidType": tipo_centroide,
            "message": result["message"],
            "evaluation": result["evaluation"]  # Información extra para debugging
        }
    
    # Fallback: umbrales globales fijos (comportamiento anterior)
    logger.warning("No hay umbrales adaptativos, usando umbral global fijo")
    
    if tipo_centroide == "fraud_centroid":
        return {
            "decision": "DESAFIAR",
            "distance": distancia,
            "centroidType": tipo_centroide,
            "message": "Patrón de fraude conocido.",
        }

    if tipo_centroide == "safe_centroid":
        if distancia <= UMBRAL_CONFIANZA_GLOBAL:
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
            "message": "Anomalía detectada, no coincide con patrones seguros.",
        }

    return {
        "decision": "DESAFIAR",
        "distance": distancia,
        "centroidType": tipo_centroide,
        "message": f"Tipo de centroide desconocido: {tipo_centroide}.",
    }


def process_transaction(account_hash: str, tx_json: Dict[str, Any], threshold_manager: Optional[ThresholdManager] = None) -> Dict[str, Optional[Any]]:
    """Ejecuta todo el flujo de inferencia para una transacción."""
    if collection is None:
        raise RuntimeError("Servicio no inicializado. Ejecuta 01_train_and_insert.py y reinicia la API.")

    vector_v_new = v.vectorize_transaction(tx_json)
    logger.info("Vector generado para %s con dimension %d", account_hash, len(vector_v_new))

    hits = m.search_silueta(collection, vector_v_new, account_hash)
    top_hit = None
    if hits is not None and len(hits) > 0:
        top_hit = hits[0]

    decision_data = tomar_decision(top_hit, account_hash=account_hash, threshold_manager=threshold_manager)
    decision_data["accountHash"] = account_hash
    return decision_data


@app.on_event("startup")
def startup_event() -> None:
    """Inicializa vectorizador, ThresholdManager y conexión a Milvus."""
    global collection, threshold_manager, startup_error
    startup_error = None

    try:
        # Conectar a Milvus
        m.connect_to_milvus()
        loaded_collection = Collection(name=m.COLLECTION_NAME)
        loaded_collection.load()
        collection = loaded_collection
        logger.info("Colección %s cargada en memoria.", m.COLLECTION_NAME)
        
        # Cargar umbrales adaptativos si están disponibles
        if USE_ADAPTIVE_THRESHOLDS:
            threshold_manager = ThresholdManager()
            logger.info("ThresholdManager inicializado con umbrales adaptativos.")
        else:
            logger.info("Umbrales adaptativos desactivados, usando umbral global.")
            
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
                "ejecuta 01_train_and_insert_v2.py y verifica la conexión a Milvus."
            ),
        )

    account_hash = request.account_hash
    tx_json = request.model_dump(by_alias=False)

    try:
        decision_data = process_transaction(account_hash, tx_json, threshold_manager=threshold_manager)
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
