import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

# --- 1. Definición de la "Receta" (Schema) ---

NUMERIC_FEATURES = ['amount', 'time_of_day']
CATEGORICAL_FEATURES = ['merchant_category', 'user_ip_country', 'device_type']
BOOLEAN_FEATURES = ['billing_address_match']

PREPROCESSOR_PATH = "vectorizer_preprocessor.joblib"

def _preprocess_dataframe(df):
    """Aplica transformaciones de tipos antes del pipeline."""
    df_copy = df.copy()
    
    # Convertir tiempo a una hora decimal
    if 'time_of_day' in df_copy.columns:
        # Asegurarse que es datetime
        dt = pd.to_datetime(df_copy['time_of_day'], format='%H:%M:%S', errors='coerce')
        df_copy['time_of_day'] = dt.dt.hour + dt.dt.minute / 60.0
    
    # Convertir booleano a entero (1/0)
    if 'billing_address_match' in df_copy.columns:
        df_copy['billing_address_match'] = df_copy['billing_address_match'].astype(int)
        
    return df_copy


def create_preprocessor():
    """Define el ColumnTransformer de Scikit-learn."""
    
    numeric_transformer = Pipeline(steps=[
        ('scaler', MinMaxScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore')) # Ignora categorías no vistas
    ])

    # Combinar todos los transformadores
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES),
            ('bool', 'passthrough', BOOLEAN_FEATURES) # bool (1/0) pasa directo
        ],
        remainder='drop' # Ignora otras columnas (ej. 'currency')
    )
    return preprocessor

def fit_preprocessor(df_sample):
    """
    Entrena el preprocesador con datos de muestra y lo guarda en disco.
    """
    print(f"Entrenando preprocesador con {len(df_sample)} registros...")
    
    # Preparar los datos de entrenamiento
    df_processed = _preprocess_dataframe(df_sample)
    
    # Crear y entrenar el pipeline
    preprocessor = create_preprocessor()
    preprocessor.fit(df_processed)
    
    # Guardar el preprocesador entrenado
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Preprocesador guardado en: {PREPROCESSOR_PATH}")
    
    # Calcular dimensiones
    try:
        dim = len(preprocessor.get_feature_names_out())
        print(f"Dimensión del vector resultante: {dim}")
        return preprocessor, dim
    except Exception as e:
        print(f"Advertencia: No se pudo obtener 'get_feature_names_out'. {e}")
        # Fallback para versiones antiguas
        test_vector = preprocessor.transform(df_processed.head(1)).toarray()[0]
        dim = len(test_vector)
        print(f"Dimensión del vector (calculada): {dim}")
        return preprocessor, dim


def load_preprocessor():
    """Carga el preprocesador entrenado desde el disco."""
    if not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(f"No se encontró {PREPROCESSOR_PATH}. "
                                "Ejecuta 01_train_and_insert.py primero.")
    
    print(f"Cargando preprocesador desde {PREPROCESSOR_PATH}...")
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return preprocessor

def vectorize_transaction(preprocessor, tx_json):
    """
    Convierte un único JSON de transacción en un vector,
    usando un preprocesador ya entrenado.
    """
    # Convertir el JSON a DataFrame
    df = pd.DataFrame([tx_json])
    
    # Aplicar las mismas transformaciones de tipos
    df_processed = _preprocess_dataframe(df)
    
    # Aplicar la transformación (vectorización)
    vector = preprocessor.transform(df_processed)
    print(f"Vector generado ({vector}).")
    
    # Devolver el vector como una lista de Python
    # Verificar si es una matriz dispersa o un array denso
    if hasattr(vector, 'toarray'):
        # Es una matriz dispersa (sparse matrix)
        return vector.toarray()[0].tolist()
    else:
        # Es un array denso (numpy.ndarray)
        return vector[0].tolist()
