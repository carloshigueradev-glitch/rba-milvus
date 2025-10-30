import json
import pandas as pd
from rba_plus_system import processor_transaction as v
from rba_plus_system import milvus_connector as m

from rba_plus_system import processor_transaction as v

def load_training_data():
    """Carga datos de entrenamiento desde train_data.json."""
    with open('rba_plus_system/data_test/train_data.json', 'r') as f:
        return json.load(f)

def get_sample_centroides():
    """Procesa datos de entrenamiento y genera vectores usando TransactionVectorizer."""
    training_data = load_training_data()
    v.generate_schema(training_data)
        
    # Crear centroides a partir de los vectores generados
    centroides = []
    i = 1
    for tx_data in training_data:
        i += 1
        # Generar con ambos formatos para compatibilidad
        centroides.append({
            "server_tx_id": i + 1,  
            "account_hash": tx_data.get('account_hash', 'UNKNOWN'),  
            "type": tx_data.get('type', 'safe_centroid'), 
            "vector":  v.vectorize_transaction(tx_data)
        })
    
    return centroides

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
            raise ValueError(f"Error: Centroide id={c['server_tx_id']} tiene "
                             f"dimensión {len(c['vector'])} pero se esperaba {vector_dim}")
    
    m.insert_centroides(collection, centroides)
    
    # Cargar la colección en memoria y verificar
    collection.load()
    print(f"\nVerificando inserción: {collection.num_entities} entidades en la colección")
    
    print("\n--- Proceso Batch completado exitosamente ---")

if __name__ == "__main__":
    main()
