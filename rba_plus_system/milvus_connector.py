from pymilvus import (
    connections, utility, Collection, CollectionSchema, 
    FieldSchema, DataType
)

# --- Constantes de Conexión y Colección ---
HOST = "localhost"
PORT = "19530"
COLLECTION_NAME = "rba_siluetas_embeddings"
VECTOR_FIELD = "vector"

def connect_to_milvus():
    """Establece la conexión por defecto a Milvus."""
    print(f"Conectando a Milvus en {HOST}:{PORT}...")
    try:
        connections.connect(
            "default", 
            host=HOST, 
            port=PORT,
            timeout=30  # Timeout más largo para dar tiempo a Milvus
        )
        print("Conexión exitosa.")
    except Exception as e:
        print(f"Error conectando a Milvus: {e}")
        raise

def create_rba_collection(dimension):
    """
    Crea la colección en Milvus para las siluetas RBA,
    si no existe ya.
    """
    if utility.has_collection(COLLECTION_NAME):
        print(f"Colección '{COLLECTION_NAME}' ya existe.")
        collection = Collection(name=COLLECTION_NAME)
        return collection

    # 1. Definir el Schema (los campos)
    fields = [
        # Clave primaria (ID del clúster).
        FieldSchema(name="cluster_pk", dtype=DataType.INT64, is_primary=True, auto_id=False),
        
        # Metadatos para filtrado
        FieldSchema(name="accountHash", dtype=DataType.VARCHAR, max_length=64,
                    description="ID del cliente"),
        FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=32, 
                    description="'safe_centroid' o 'fraud_centroid'"),
        
        # El vector
        FieldSchema(name=VECTOR_FIELD, dtype=DataType.FLOAT_VECTOR, dim=dimension)
    ]
    
    schema = CollectionSchema(fields, description="Siluetas de Comportamiento RBA+")
    
    # 2. Crear la Colección
    print(f"Creando colección '{COLLECTION_NAME}' con dimensión {dimension}...")
    collection = Collection(name=COLLECTION_NAME, schema=schema)
    
    # 3. Crear el Índice (para búsqueda rápida)
    # Usamos HNSW con distancia Euclidiana (L2), ideal para K-Means
    index_params = {
        "metric_type": "L2",
        "index_type": "HNSW",
        "params": {"M": 8, "efConstruction": 64}
    }
    
    print("Creando índice HNSW para el vector...")
    collection.create_index(
        field_name=VECTOR_FIELD, 
        index_params=index_params
    )
    
    print("Colección e índice creados exitosamente.")
    return collection

def insert_centroides(collection, centroides_data_list):
    """
    Inserta o actualiza (Upsert) una lista de centroides en Milvus.
    `centroides_data_list` es una lista de diccionarios.
    """
    if not centroides_data_list:
        print("No hay centroides para insertar.")
        return

    # Preparar los datos por columnas
    data = [
        [c["cluster_pk"] for c in centroides_data_list],
        [c["accountHash"] for c in centroides_data_list],
        [c["type"] for c in centroides_data_list],
        [c[VECTOR_FIELD] for c in centroides_data_list]
    ]

    print(f"Insertando/Actualizando {len(centroides_data_list)} centroides...")
    
    # Usamos Upsert: si el cluster_pk ya existe, lo actualiza.
    # Si no, lo inserta. Perfecto para actualizar siluetas.
    mr = collection.upsert(data)
    
    print(f"Upsert completado. Claves primarias afectadas: {mr.primary_keys}")
    return mr

def search_silueta(collection, vector, account_hash, k=1):
    """
    Busca el vector (k=1) más cercano para un accountHash específico.
    """
    
    # 1. Parámetros de búsqueda (ef > k)
    search_params = {
        "metric_type": "L2", # Debe coincidir con el índice
        "params": {"ef": 64}
    }
    
    # 2. Expresión de filtrado (el 'WHERE' de SQL)
    # Esto asegura que solo buscamos en los centroides del cliente correcto.
    filter_expr = f'accountHash == "{account_hash}"'
    
    print(f"Buscando k={k} vecinos para {account_hash}...")

    # 3. Ejecutar la búsqueda
    results = collection.search(
        data=[vector],                       # El vector de la transacción (V_new)
        anns_field=VECTOR_FIELD,             # El campo donde buscar
        param=search_params,
        limit=k,                             # k=1
        expr=filter_expr,                    # El filtro
        output_fields=["type", "accountHash"] # Qué metadatos queremos de vuelta
    )
    
    # 4. Devolver los "hits" (resultados)
    # results[0] corresponde a la búsqueda del primer vector en 'data'
    return results[0]
