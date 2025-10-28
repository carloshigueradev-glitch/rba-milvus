from rba_plus_system import vectorizer as v
from rba_plus_system import milvus_connector as m
from pymilvus import Collection

# --- Lógica de Decisión (Basada en tu documento) ---
UMBRAL_CONFIANZA = 0.5 # Este umbral es crucial. Define qué tan "lejos" puede estar
                       # una transacción de un centroide seguro para seguir
                       # considerándose normal.

def tomar_decision(hit):
    """
    Aplica la lógica de negocio RBA+ al resultado de Milvus.
    """
    if not hit:
        print("  ADVERTENCIA: No se encontraron centroides para este cliente.")
        return "DESAFIAR" # Si no hay historial, se desafía

    distancia = hit.distance
    tipo_centroide = hit.entity.get('type')
    
    print(f"  Centroide más cercano encontrado:")
    print(f"    - ID (pk): {hit.id}")
    print(f"    - Tipo:    {tipo_centroide}")
    print(f"    - Distancia (L2): {distancia:.4f}")

    # Lógica de decisión
    if tipo_centroide == "fraud_centroid":
        # Se parece a un fraude conocido
        print("  DECISIÓN: DESAFIAR (Patrón de fraude conocido)")
        return "DESAFIAR"
    
    if tipo_centroide == "safe_centroid":
        if distancia <= UMBRAL_CONFIANZA:
            # Se parece a un comportamiento normal
            print("  DECISIÓN: CONFIABLE (Comportamiento normal)")
            return "CONFIABLE"
        else:
            # No se parece a nada normal (Anomalía)
            print("  DECISIÓN: DESAFIAR (Anomalía, no coincide con patrones seguros)")
            return "DESAFIAR"
    
    return "DESAFIAR" # Fallback

def simular_transaccion(account_hash, tx_json):
    """
    Simula el flujo completo de inferencia para una transacción.
    """
    print(f"\n--- Simulando Inferencia para {account_hash} ---")
    print(f"Transacción JSON: {tx_json}")
    
    # 1. Cargar el vectorizador (ya entrenado)
    preprocessor = v.load_preprocessor()

    # 2. Vectorizar la nueva transacción
    vector_v_new = v.vectorize_transaction(preprocessor, tx_json)
    print(f"Vector (V_new) generado (dim={len(vector_v_new)}).")

    # 3. Conectar a Milvus y cargar la colección
    # (En una API real, la conexión y la colección estarían vivas)
    m.connect_to_milvus()
    collection = Collection(name=m.COLLECTION_NAME)
    collection.load() # Cargar datos en memoria para buscar
    print("Colección de Milvus cargada en memoria.")

    # 4. Buscar en Milvus
    hits = m.search_silueta(collection, vector_v_new, account_hash)

    # 5. Tomar decisión
    decision = tomar_decision(hits[0] if hits else None)
    print(f"--- Resultado final para {account_hash}: {decision} ---")

def main():
    # --- Simulación 1: Transacción Normal para CLIENTE_A ---
    # Se parece a un centroide seguro de CLIENTE_A
    tx_normal = {
        "amount": 110.0,
        "currency": "USD",
        "merchant_category": "electronics",
        "user_ip_country": "US",
        "time_of_day": "15:00:00",
        "device_type": "mobile",
        "billing_address_match": True
    }
    simular_transaccion("CLIENTE_A", tx_normal)

    # --- Simulación 2: Transacción Anómala para CLIENTE_A ---
    # Se parece a un centroide de fraude
    tx_anomala = {
        "amount": 2500.0,
        "currency": "USD",
        "merchant_category": "jewelry",
        "user_ip_country": "MX", # Diferente
        "time_of_day": "03:00:00", # Raro
        "device_type": "tablet",
        "billing_address_match": True
    }
    simular_transaccion("CLIENTE_A", tx_anomala)

if __name__ == "__main__":
    main()
