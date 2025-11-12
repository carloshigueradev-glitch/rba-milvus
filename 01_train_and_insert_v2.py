# 01_train_and_insert_kmeans.py
import json
import math
import numpy as np
import pandas as pd
from collections import defaultdict

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score

from rba_plus_system import processor_transaction as v
from rba_plus_system import milvus_connector as m

# =========================
# Configuración
# =========================
MIN_TX_PER_GROUP = 10         # si un cliente/grupo tiene menos de esto → K=1
K_MIN, K_MAX = 2, 6           # rango para buscar K
USE_MINIBATCH_THRESHOLD = 5000  # si un grupo tiene >= este n → usar MiniBatchKMeans
RANDOM_STATE = 42

# Si tienes etiquetas por transacción (ej. 'safe'/'fraud'), pon esto a True
SPLIT_BY_TYPE = True  # si False, K-Means único por cliente y se etiqueta como 'unknown' o mayoría

# =========================
# Carga y vectorización
# =========================
def load_training_data(path='rba_plus_system/data_test/train_data.json'):
    with open(path, 'r') as f:
        return json.load(f)

def build_dataframe_and_vectors(training_data):
    """
    Vectoriza con tu pipeline y retorna:
      - df: DataFrame con columnas clave (account_hash, type, ...)
      - X: np.ndarray [n_samples, d] con los vectores en el mismo orden que df
    """
    v.generate_schema(training_data)
    vectors = v.vectorize_transactions(training_data)  # List/np.array aligned with training_data

    # Asegurar np.array float32 para Milvus/HNSW L2
    X = np.asarray(vectors, dtype=np.float32)

    # Construir DataFrame con metadatos que vayas a agrupar
    rows = []
    for i, tx in enumerate(training_data):
        rows.append({
            "row_id": i,
            "account_hash": tx.get("account_hash", "UNKNOWN"),
            "type": tx.get("type", "unknown"),  # p.ej. 'safe'/'fraud' si existe
        })
    df = pd.DataFrame(rows)
    return df, X

# =========================
# Selección de K
# =========================
def choose_k(X_group):
    """Devuelve el K recomendado para un conjunto X_group."""
    n = len(X_group)
    if n < MIN_TX_PER_GROUP:
        return 1
    # Si n pequeño, probamos varios K y elegimos por silueta (fallback inercia)
    best_k = 1
    best_score = -1.0
    ks = list(range(max(K_MIN, 2), min(K_MAX, n) + 1))
    for k in ks:
        km = KMeans(n_clusters=k, n_init="auto", random_state=RANDOM_STATE).fit(X_group)
        # Silhouette solo si hay >1 cluster
        if len(set(km.labels_)) > 1:
            try:
                s = silhouette_score(X_group, km.labels_)
            except Exception:
                s = -1.0
        else:
            s = -1.0
        if s > best_score:
            best_score = s
            best_k = k
    return best_k if best_k > 0 else 1

# =========================
# Entrenamiento por grupo
# =========================
def fit_kmeans(X_group, k):
    """Devuelve (centros, labels) entrenando K o MiniBatchKMeans según tamaño."""
    if len(X_group) >= USE_MINIBATCH_THRESHOLD:
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto", batch_size=2048)
    else:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
    labels = km.fit_predict(X_group)
    return km.cluster_centers_, labels

def compute_distance_stats(X_group, centers, labels):
    """
    Devuelve diccionario con estadísticas de distancias para cada cluster:
    {
      cid: {
        "p95": float,
        "p75": float,
        "mean": float,
        "std": float,
        "max": float,
        "count": int
      }
    }
    """
    stats = {}
    for cid in range(len(centers)):
        idx = (labels == cid)
        if idx.sum() == 0:
            stats[cid] = {
                "p95": 0.0,
                "p75": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "max": 0.0,
                "count": 0
            }
            continue
        
        # Distancia Euclidiana a su centro
        dists = np.linalg.norm(X_group[idx] - centers[cid], axis=1)
        
        stats[cid] = {
            "p95": float(np.percentile(dists, 95)),
            "p75": float(np.percentile(dists, 75)),
            "mean": float(np.mean(dists)),
            "std": float(np.std(dists)),
            "max": float(np.max(dists)),
            "count": int(idx.sum())
        }
    
    return stats

# =========================
# Pipeline principal
# =========================
def train_and_build_centroids(training_data):
    """
    Devuelve una tupla:
      (centroids_list, vector_dim, threshold_stats_dict)
    
    donde threshold_stats_dict es:
      {
        "account_hash_1": {
          "safe_centroid": [
            {"cluster_id": 0, "p95": 100.5, "mean": 50.2, "std": 15.3, "count": 100},
            ...
          ],
          "fraud_centroid": [...]
        },
        ...
      }
    """
    df, X = build_dataframe_and_vectors(training_data)
    vector_dim = X.shape[1]
    print(f"[INFO] Dimensión de embedding: {vector_dim}. Registros: {len(df)}")

    # Agrupación por account y, si procede, por type
    groups = []
    if SPLIT_BY_TYPE:
        groups = list(df.groupby(["account_hash", "type"]).groups.items())
    else:
        groups = list(df.groupby(["account_hash"]).groups.items())

    centroids = []
    threshold_stats = {}  # dict para almacenar stats por account_hash
    seq_id = 1

    for key, idxs in groups:
        idxs = list(idxs)
        Xg = X[idxs]
        if Xg.size == 0:
            continue

        # Decide K
        k = choose_k(Xg)
        centers, labels = fit_kmeans(Xg, k)
        stats = compute_distance_stats(Xg, centers, labels)

        # Etiqueta del cluster
        if SPLIT_BY_TYPE:
            account_hash, tx_type = key  # p.ej. 'safe'/'fraud'
            base_label = f"{tx_type}_centroid"
        else:
            account_hash = key if isinstance(key, str) else key[0]
            tx_types = df.iloc[idxs]["type"]
            majority = tx_types.mode().iloc[0] if not tx_types.empty else "unknown"
            base_label = f"{majority}_centroid"

        # Inicializar entry para este account si no existe
        if account_hash not in threshold_stats:
            threshold_stats[account_hash] = {}
        if base_label not in threshold_stats[account_hash]:
            threshold_stats[account_hash][base_label] = []

        # Crear registros a insertar en Milvus
        for cid in range(len(centers)):
            centroid_entry = {
                "server_tx_id": seq_id,
                "account_hash": account_hash,
                "type": base_label,
                "vector": centers[cid].astype(np.float32).tolist(),
            }
            centroids.append(centroid_entry)
            
            # Guardar stats para este cluster
            cluster_stats = {
                "cluster_id": cid,
                "p95": stats[cid]["p95"],
                "p75": stats[cid]["p75"],
                "mean": stats[cid]["mean"],
                "std": stats[cid]["std"],
                "max": stats[cid]["max"],
                "count": stats[cid]["count"]
            }
            threshold_stats[account_hash][base_label].append(cluster_stats)
            
            print(f"[GROUP {account_hash} / {base_label}] "
                  f"cluster={cid} k={len(centers)} size={(labels==cid).sum()} "
                  f"p95={stats[cid]['p95']:.2f} mean={stats[cid]['mean']:.2f} "
                  f"std={stats[cid]['std']:.2f}")
            seq_id += 1

    return centroids, vector_dim, threshold_stats

# =========================
# Main
# =========================
def main():
    print("--- Entrenamiento con K-means y carga de centroides ---")

    print("\n[Paso 1: Cargando y vectorizando]")
    training_data = load_training_data()
    centroids, vector_dim, threshold_stats = train_and_build_centroids(training_data)
    if not centroids:
        raise RuntimeError("No se generaron centroides.")

    # Guardar threshold_stats en JSON para usar luego en inferencia
    with open("rba_plus_system/data_test/threshold_stats.json", "w") as f:
        json.dump(threshold_stats, f, indent=2)
    print("[INFO] Threshold stats guardados en threshold_stats.json")

    print("\n[Paso 2: Conectando y preparando colección Milvus]")
    m.connect_to_milvus()
    collection = m.create_rba_collection(dimension=vector_dim)  # usa tu índice HNSW L2

    print("\n[Paso 3: Insertando centroides]")
    # Validación de dimensión
    for c in centroids:
        if len(c["vector"]) != vector_dim:
            raise ValueError(f"Centroide {c['server_tx_id']} con dimensión {len(c['vector'])} != {vector_dim}")

    m.insert_centroides(collection, centroids)
    collection.load()
    print("\n--- Proceso completado ---")

if __name__ == "__main__":
    main()
