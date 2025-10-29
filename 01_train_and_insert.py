from rba_plus_system import processor_transaction as v
from rba_plus_system import milvus_connector as m

def get_sample_data():
    """Genera datos de muestra para entrenar el vectorizador."""
    return [
        {'amount': 99.50, 'time_of_day': '14:30:00', 'merchant_category': 'electronics', 'user_ip_country': 'US', 'device_type': 'mobile', 'billing_address_match': True},
        {'amount': 15.00, 'time_of_day': '08:12:00', 'merchant_category': 'food', 'user_ip_country': 'MX', 'device_type': 'desktop', 'billing_address_match': False},
        {'amount': 1000.0, 'time_of_day': '23:01:00', 'merchant_category': 'jewelry', 'user_ip_country': 'US', 'device_type': 'tablet', 'billing_address_match': True},
        {'amount': 5.00, 'time_of_day': '10:00:00', 'merchant_category': 'food', 'user_ip_country': 'US', 'device_type': 'mobile', 'billing_address_match': True},
        {'amount': 250.0, 'time_of_day': '18:45:00', 'merchant_category': 'electronics', 'user_ip_country': 'CA', 'device_type': 'desktop', 'billing_address_match': True},
    ]

def get_sample_centroides():
    """Simula la salida de tu proceso K-Means."""
    data = get_sample_data()

    centroide_a_safe_1 = v.vectorize_transaction(data[0])
    centroide_a_safe_2 = v.vectorize_transaction(data[1])
    centroide_a_fraud_1 = v.vectorize_transaction(data[2])
    centroide_b_safe_1 = v.vectorize_transaction(data[3])

    return [
        {"cluster_pk": 1, "accountHash": "CLIENTE_A", "type": "safe_centroid", "vector": centroide_a_safe_1},
        {"cluster_pk": 2, "accountHash": "CLIENTE_A", "type": "safe_centroid", "vector": centroide_a_safe_2},
        {"cluster_pk": 3, "accountHash": "CLIENTE_A", "type": "fraud_centroid", "vector": centroide_a_fraud_1},
        {"cluster_pk": 4, "accountHash": "CLIENTE_B", "type": "safe_centroid", "vector": centroide_b_safe_1}
    ]

def main():
    print("--- Iniciando Proceso Batch de Entrenamiento y Carga ---")
    
    print("\n[Paso 1: Generando embeddings base]")
    centroides = get_sample_centroides()
    if not centroides:
        raise RuntimeError("No se generaron centroides de ejemplo.")

    vector_dim = len(centroides[0]["vector"])
    print(f"Dimensión de embedding detectada: {vector_dim}")
    
    # 2. Conectar a Milvus y crear colección
    print("\n[Paso 2: Configurando Milvus]")
    m.connect_to_milvus()
    collection = m.create_rba_collection(dimension=vector_dim)

    # 3. Simular K-Means e insertar centroides
    print("\n[Paso 3: Insertando Siluetas (Centroides)]")
    
    # Validar que los vectores de ejemplo tengan la dimensión correcta
    for c in centroides:
        if len(c["vector"]) != vector_dim:
            raise ValueError(f"Error: Centroide pk={c['cluster_pk']} tiene "
                             f"dimensión {len(c['vector'])} pero se esperaba {vector_dim}")

    m.insert_centroides(collection, centroides)
    
    print("\n--- Proceso Batch completado exitosamente ---")

if __name__ == "__main__":
    main()
