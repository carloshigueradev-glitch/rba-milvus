import json
import pandas as pd
from typing import Dict, List, Sequence

from rba_plus_system.vectorizer.transform import TransactionVectorizer

SCHEMA_PATH = "training_schema.json"


def generate_schema(training_data: Sequence[Dict]) -> List[List[float]]:
  
    df_train = pd.DataFrame(training_data)
    
    # Crear vectorizador
    vectorizer = TransactionVectorizer()
    
    # Entrenar
    vectorizer.fit(df_train)

    # Guardar esquema
    vectorizer.save_schema(SCHEMA_PATH)
    

def vectorize_transaction(transaction: Dict) -> List[float]:
    df_new = pd.DataFrame([transaction])
    # Cargar vectorizador con esquema guardado
    vectorizer = TransactionVectorizer.load_schema(SCHEMA_PATH)
    
    # Transformar
    X_new, feature_names = vectorizer.transform(df_new)
    return X_new[0].tolist()