"""""
Interfaz CLI para vectorizar transacciones.Interfaz CLI para vectorizar transacciones.



Usa TransactionVectorizer de transform.py para procesar transaccionesUsa TransactionVectorizer de transform.py para procesar transacciones

desde archivos JSON y exportar vectores en formato NumPy.desde archivos JSON y exportar vectores en formato NumPy.
"""""

import jsonimport json

import argparseimport argparse

import numpy as npimport numpy as np

import pandas as pdimport pandas as pd

from typing import Dictfrom typing import Dict

from rba_plus_system.vectorizer.transaction_vectorizer import TransactionVectorizerfrom transform import TransactionVectorizer





def consolidate_merchant_fields(df: pd.DataFrame) -> pd.DataFrame:def consolidate_merchant_fields(df: pd.DataFrame) -> pd.DataFrame:

    """    """

    Consolida merchant_id y merchant_name en un único campo 'merchant'.    Consolida merchant_id y merchant_name en un único campo 'merchant'.

        

    Prioridad:    Prioridad:

    1. Si existe 'merchant', mantenerlo    1. Si existe 'merchant', mantenerlo

    2. Si existen ambos merchant_id y merchant_name, concatenar    2. Si existen ambos merchant_id y merchant_name, concatenar

    3. Si existe solo merchant_id o merchant_name, usarlos    3. Si existe solo merchant_id o merchant_name, usarlos

    """    """

    if "merchant" not in df.columns:    if "merchant" not in df.columns:

        if "merchant_id" in df.columns and "merchant_name" in df.columns:        if "merchant_id" in df.columns and "merchant_name" in df.columns:

            df["merchant"] = (df["merchant_id"].astype(str) + "_" +             df["merchant"] = (df["merchant_id"].astype(str) + "_" + 

                            df["merchant_name"].astype(str))                            df["merchant_name"].astype(str))

        elif "merchant_id" in df.columns:        elif "merchant_id" in df.columns:

            df["merchant"] = df["merchant_id"]            df["merchant"] = df["merchant_id"]

        elif "merchant_name" in df.columns:        elif "merchant_name" in df.columns:

            df["merchant"] = df["merchant_name"]            df["merchant"] = df["merchant_name"]

        

    return df    return df





def prepare_capped_fields(df: pd.DataFrame, caps: Dict[str, int]) -> pd.DataFrame:def prepare_capped_fields(df: pd.DataFrame, caps: Dict[str, int]) -> pd.DataFrame:

    """Prepara campos categóricos de alta cardinalidad como strings."""    """Prepara campos categóricos de alta cardinalidad como strings."""

    for field, _ in caps.items():    for field, _ in caps.items():

        if field in df.columns:        if field in df.columns:

            if field == "merchant_mcc" or field == "acquirer_bin":            if field == "merchant_mcc" or field == "acquirer_bin":

                df[field] = df[field].astype("Int64").astype("string")                df[field] = df[field].astype("Int64").astype("string")

            elif field == "account_bin":            elif field == "account_bin":

                df[field] = df[field].astype("string")                df[field] = df[field].astype("string")

        

    return df    return df





def main():def main_old(series: pd.Series) -> tuple[pd.Series, pd.Series]:

    parser = argparse.ArgumentParser(    """Convierte una columna a booleano (0/1) y devuelve máscara de valores faltantes."""

        description="Vectoriza transacciones a formato numérico"    s_str = series.astype("string").str.lower()

    )    missing = s_str.isna()

        

    # Archivos    is_true = s_str.isin(TRUE_VALS)

    parser.add_argument("--input", required=True,     is_false = s_str.isin(FALSE_VALS)

                       help="JSON con lista de transacciones")    

    parser.add_argument("--out_vectors", default="X.npy",     # Si no es claro, intentar como número

                       help="Archivo de salida para vectores (.npy)")    numeric = pd.to_numeric(s_str, errors="coerce")

    parser.add_argument("--out_features", default="feature_names.json",     is_true = is_true | (numeric == 1)

                       help="Archivo con nombres de features")    is_false = is_false | (numeric == 0)

    parser.add_argument("--out_meta", default="meta.csv",     

                       help="CSV con metadata (account_hash, date)")    result = pd.Series(0.0, index=series.index, dtype="float32")

        result[is_true] = 1.0

    # Esquema    

    parser.add_argument("--save_schema", help="Guardar esquema en JSON")    missing = missing | ~(is_true | is_false)

    parser.add_argument("--load_schema", help="Cargar esquema existente")    return result, missing.astype("float32")

    

    # Opcionesdef calculate_robust_params(series: pd.Series) -> tuple[float, float]:

    parser.add_argument("--normalize", choices=["l1", "l2"],     """Calcula mediana e IQR para escalado robusto."""

                       help="Normalización de vectores")    vals = pd.to_numeric(series, errors="coerce")

    parser.add_argument("--include_account_hash", action="store_true",     median = np.nanmedian(vals)

                       help="Incluir sin/cos del account_hash")    q1 = np.nanpercentile(vals, 25)

        q3 = np.nanpercentile(vals, 75)

    # Campos de alta cardinalidad (con límite top-K)    iqr = q3 - q1

    parser.add_argument("--cap_merchant_mcc", type=int, default=0,     

                       help="Top-K para merchant_mcc (0=desactivado)")    # Valores por defecto si hay problemas

    parser.add_argument("--cap_acquirer_bin", type=int, default=0,     if not np.isfinite(median):

                       help="Top-K para acquirer_bin (0=desactivado)")        median = 0.0

    parser.add_argument("--cap_account_bin", type=int, default=0,     if not np.isfinite(iqr) or iqr == 0:

                       help="Top-K para account_bin (0=desactivado)")        iqr = 1.0

    

    args = parser.parse_args()    return float(median), float(iqr)



    # Cargar datos

    print(f"📖 Cargando: {args.input}")def apply_robust_scaling(series: pd.Series, median: float, iqr: float) -> tuple[pd.Series, pd.Series]:

    with open(args.input, "r", encoding="utf-8") as f:    """Aplica escalado robusto y devuelve máscara de faltantes."""

        data = json.load(f)    vals = pd.to_numeric(series, errors="coerce")

    df = pd.DataFrame(data)    missing = vals.isna()

    print(f"✓ {len(df)} transacciones cargadas")    scaled = (vals.fillna(median) - median) / iqr

    return scaled.astype("float32"), missing.astype("float32")

    # Consolidar campos merchant

    df = consolidate_merchant_fields(df)def encode_date_cyclic(series: pd.Series) -> tuple[np.ndarray, List[str]]:

    """Convierte fechas en componentes cíclicos (sin/cos) para hora, día, mes."""

    # Configurar campos categóricos con límite    dt = pd.to_datetime(series, errors="coerce", utc=False)

    capped = {}    missing = dt.isna().astype("float32")

    if args.cap_merchant_mcc > 0:    

        capped["merchant_mcc"] = args.cap_merchant_mcc    # Hora del día (0-23)

    if args.cap_acquirer_bin > 0:    hour = dt.dt.hour.fillna(0)

        capped["acquirer_bin"] = args.cap_acquirer_bin    hour_sin = np.sin(2 * np.pi * hour / 24).astype("float32")

    if args.cap_account_bin > 0:    hour_cos = np.cos(2 * np.pi * hour / 24).astype("float32")

        capped["account_bin"] = args.cap_account_bin    

    # Día de semana (0=lunes, 6=domingo)

    df = prepare_capped_fields(df, capped)    weekday = dt.dt.weekday.fillna(0)

    weekday_sin = np.sin(2 * np.pi * weekday / 7).astype("float32")

    # Crear o cargar vectorizador    weekday_cos = np.cos(2 * np.pi * weekday / 7).astype("float32")

    if args.load_schema:    

        print(f"📂 Cargando esquema: {args.load_schema}")    # Mes del año (1-12)

        vectorizer = TransactionVectorizer.load_schema(args.load_schema)    month = (dt.dt.month.fillna(1) - 1)

        vectorizer.include_account_hash = args.include_account_hash    month_sin = np.sin(2 * np.pi * month / 12).astype("float32")

        vectorizer.schema["include_account_hash"] = args.include_account_hash    month_cos = np.cos(2 * np.pi * month / 12).astype("float32")

    else:    

        print("🔧 Entrenando vectorizador...")    features = np.column_stack([

        vectorizer = TransactionVectorizer(        hour_sin, hour_cos, 

            capped_categorical=capped if capped else None,        weekday_sin, weekday_cos, 

            include_account_hash=args.include_account_hash        month_sin, month_cos, 

        )        missing.values

        vectorizer.fit(df)    ])

            

        if args.save_schema:    names = [

            vectorizer.save_schema(args.save_schema)        "date_hour_sin", "date_hour_cos",

            print(f"✓ Esquema guardado: {args.save_schema}")        "date_weekday_sin", "date_weekday_cos",

        "date_month_sin", "date_month_cos",

    # Transformar        "date_missing"

    print("🔄 Transformando transacciones...")    ]

    X, feature_names = vectorizer.transform(df, normalize=args.normalize)    

    return features, names

    # Guardar vectores

    np.save(args.out_vectors, X)def get_categories(series: pd.Series, max_categories: Optional[int] = None, 

    print(f"✓ Vectores guardados: {args.out_vectors}")                   known_categories: Optional[List[str]] = None) -> List[str]:

        """

    # Guardar nombres de features    Obtiene la lista de categorías para one-hot encoding.

    with open(args.out_features, "w", encoding="utf-8") as f:    Siempre incluye "__UNK__" para valores desconocidos.

        json.dump(feature_names, f, indent=2, ensure_ascii=False)    Si hay muchas categorías, toma las más frecuentes y agrega "__OTHER__".

    print(f"✓ Features guardadas: {args.out_features}")    """

        if known_categories:

    # Guardar metadata        categories = list(known_categories)

    meta_cols = [col for col in ["account_hash", "date"] if col in df.columns]    else:

    if meta_cols:        vals = series.dropna().astype("string")

        df[meta_cols].to_csv(args.out_meta, index=False)        counts = Counter(vals)

        print(f"✓ Metadata guardada: {args.out_meta}")        

        if max_categories and len(counts) > max_categories:

    # Reporte final            # Tomar las más frecuentes

    print("\n" + "="*50)            top = [cat for cat, _ in counts.most_common(max_categories)]

    print("📊 REPORTE DE VECTORIZACIÓN")            categories = top + ["__OTHER__"]

    print("="*50)        else:

    print(f"Transacciones procesadas: {len(df)}")            categories = sorted(list(counts.keys()))

    print(f"Dimensión de vector: {X.shape[1]}")    

    print(f"Características totales: {len(feature_names)}")    # Agregar desconocido si no existe

    if args.normalize:    if "__UNK__" not in categories:

        print(f"Normalización: {args.normalize.upper()}")        categories = ["__UNK__"] + categories

    print("="*50 + "\n")    

    return categories



if __name__ == "__main__":

    main()def create_onehot_encoding(series: pd.Series, categories: List[str], 

                           prefix: str) -> tuple[np.ndarray, List[str]]:
    """Crea matriz one-hot para una columna categórica."""
    s = series.astype("string")
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    
    has_other = "__OTHER__" in cat_to_idx
    unk_idx = cat_to_idx["__UNK__"]
    other_idx = cat_to_idx.get("__OTHER__")
    
    # Convertir valores a índices
    indices = []
    for val in s:
        if pd.isna(val):
            indices.append(unk_idx)
        else:
            val_str = str(val)
            if val_str in cat_to_idx:
                indices.append(cat_to_idx[val_str])
            else:
                indices.append(other_idx if has_other else unk_idx)
    
    # Crear matriz one-hot
    n_rows = len(series)
    n_cols = len(categories)
    matrix = np.zeros((n_rows, n_cols), dtype="float32")
    matrix[np.arange(n_rows), np.array(indices, dtype=int)] = 1.0
    
    feature_names = [f"{prefix}={cat}" for cat in categories]
    return matrix, feature_names

def normalize_l2(matrix: np.ndarray) -> np.ndarray:
    """Normaliza vectores con norma L2."""
    norm = np.sqrt((matrix * matrix).sum(axis=1, keepdims=True) + 1e-12)
    return matrix / norm


# -------------------------------
# Vectorizador
# -------------------------------

class TransactionVectorizer:
    """
    Convierte transacciones en vectores numéricos.
    
    Columnas por defecto:
    - Categóricas: merchant, merchant_country_alfa3, currency_alfa3_code, account_brand, 
                   device_channel, authentication_status, eci, protocol_version
    - Numéricas: amount, browser_screen_height, browser_screen_width
    - Booleanas: browser_javascript_enabled, browser_java_enabled
    - Fecha: date
    """
    
    def __init__(self,
                 categorical_fields: Optional[List[str]] = None,
                 capped_categorical: Optional[Dict[str, int]] = None,
                 numeric_fields: Optional[List[str]] = None,
                 boolean_fields: Optional[List[str]] = None,
                 date_field: str = "date",
                 include_account_hash: bool = False):
        
        # Campos categóricos simples (one-hot completo)
        self.categorical_fields = categorical_fields or [
            "merchant",
            "merchant_country_alfa3",
            "currency_alfa3_code",
            "account_brand",
            "device_channel",
            "authentication_status",
            "eci",
            "protocol_version",
        ]
        
        # Campos categóricos con límite (top-K + __OTHER__)
        # Ejemplo: {"merchant_mcc": 50, "acquirer_bin": 50}
        self.capped_categorical = capped_categorical or {}
        
        # Campos numéricos (escalado robusto)
        self.numeric_fields = numeric_fields or [
            "amount", 
            "browser_screen_height", 
            "browser_screen_width"
        ]
        
        # Campos booleanos
        self.boolean_fields = boolean_fields or [
            "browser_javascript_enabled", 
            "browser_java_enabled"
        ]
        
        self.date_field = date_field
        self.include_account_hash = include_account_hash
        
        # Esquema (se llena con fit)
        self.schema = {
            "categorical_maps": {},
            "capped_maps": {},
            "robust_params": {},
            "feature_names": [],
            "include_account_hash": include_account_hash,
            "date_field": date_field
        }

    @staticmethod
    def _hash_to_angle(hash_str: str) -> float:
        """Convierte un hash en ángulo [0, 2π) para codificación sin/cos."""
        if hash_str is None or (isinstance(hash_str, float) and np.isnan(hash_str)):
            return 0.0
        try:
            h = int(str(hash_str)[:16], 16)
        except Exception:
            h = abs(hash(str(hash_str))) & 0xFFFFFFFF
        return (h % 10_000_000) / 10_000_000.0 * 2 * np.pi

    def fit(self, df: pd.DataFrame):
        """Aprende los parámetros de transformación desde los datos."""
        feature_names = []

        # 1) Fecha -> componentes cíclicos
        _, date_names = encode_date_cyclic(df[self.date_field])
        feature_names.extend(date_names)

        # 2) Numéricos (escalado robusto)
        for field in self.numeric_fields:
            median, iqr = calculate_robust_params(df[field])
            self.schema["robust_params"][field] = {"median": median, "iqr": iqr}
            feature_names.append(f"{field}_scaled")
            feature_names.append(f"{field}_missing")

        # 3) Booleanos
        for field in self.boolean_fields:
            feature_names.append(f"{field}_bool")
            feature_names.append(f"{field}_missing")

        # 4) Categóricos simples
        for field in self.categorical_fields:
            categories = get_categories(df[field])
            self.schema["categorical_maps"][field] = categories
            feature_names.extend([f"{field}={cat}" for cat in categories])

        # 5) Categóricos con límite
        for field, max_cats in self.capped_categorical.items():
            categories = get_categories(df[field], max_categories=max_cats)
            self.schema["capped_maps"][field] = categories
            feature_names.extend([f"{field}={cat}" for cat in categories])

        # 6) account_hash (opcional)
        if self.include_account_hash and "account_hash" in df.columns:
            feature_names.extend(["account_hash_sin", "account_hash_cos"])

        self.schema["feature_names"] = feature_names
        return self

    def transform(self, df: pd.DataFrame, normalize: Optional[str] = None):
        """Convierte transacciones en vectores usando el esquema aprendido."""
        blocks = []
        feature_names = []

        # Fecha
        date_matrix, date_names = encode_date_cyclic(df[self.date_field])
        blocks.append(date_matrix)
        feature_names.extend(date_names)

        # Numéricos
        for field in self.numeric_fields:
            params = self.schema["robust_params"][field]
            scaled, missing = apply_robust_scaling(df[field], params["median"], params["iqr"])
            blocks.append(np.column_stack([scaled.values, missing.values]))
            feature_names.extend([f"{field}_scaled", f"{field}_missing"])

        # Booleanos
        for field in self.boolean_fields:
            bool_vals, missing = convert_to_boolean(df[field])
            blocks.append(np.column_stack([bool_vals.values, missing.values]))
            feature_names.extend([f"{field}_bool", f"{field}_missing"])

        # Categóricos simples
        for field, categories in self.schema["categorical_maps"].items():
            matrix, names = create_onehot_encoding(df[field], categories, field)
            blocks.append(matrix)
            feature_names.extend(names)

        # Categóricos con límite
        for field, categories in self.schema["capped_maps"].items():
            matrix, names = create_onehot_encoding(df[field], categories, field)
            blocks.append(matrix)
            feature_names.extend(names)

        # account_hash (opcional)
        if self.schema.get("include_account_hash", False) and "account_hash" in df.columns:
            angles = df["account_hash"].astype("string").apply(self._hash_to_angle).astype("float32")
            sin_vals = np.sin(angles).values.reshape(-1, 1).astype("float32")
            cos_vals = np.cos(angles).values.reshape(-1, 1).astype("float32")
            blocks.append(np.hstack([sin_vals, cos_vals]))
            feature_names.extend(["account_hash_sin", "account_hash_cos"])

        # Combinar bloques
        X = np.hstack(blocks).astype("float32")

        # Normalización
        if normalize:
            if normalize.lower() == "l2":
                X = normalize_l2(X)
            elif normalize.lower() == "l1":
                row_sum = np.abs(X).sum(axis=1, keepdims=True) + 1e-12
                X = X / row_sum

        # Verificar coherencia
        assert feature_names == self.schema["feature_names"], \
            "El orden de features no coincide con el esquema guardado."
        
        return X, feature_names

    def save_schema(self, path: str):
        """Guarda el esquema de transformación en JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.schema, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_schema(cls, path: str):
        """Carga un esquema previamente guardado."""
        with open(path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        
        vectorizer = cls()
        vectorizer.schema = schema
        vectorizer.categorical_fields = list(schema["categorical_maps"].keys())
        vectorizer.capped_categorical = {k: len(v) for k, v in schema["capped_maps"].items()}
        vectorizer.date_field = schema.get("date_field", "date")
        vectorizer.include_account_hash = schema.get("include_account_hash", False)
        vectorizer.numeric_fields = list(schema["robust_params"].keys())
        
        return vectorizer

# -------------------------------
# CLI
# -------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Vectoriza transacciones a formato numérico"
    )
    
    # Archivos
    parser.add_argument("--input", required=True, 
                       help="JSON con lista de transacciones")
    parser.add_argument("--out_vectors", default="X.npy", 
                       help="Archivo de salida para vectores (.npy)")
    parser.add_argument("--out_features", default="feature_names.json", 
                       help="Archivo con nombres de features")
    parser.add_argument("--out_meta", default="meta.csv", 
                       help="CSV con metadata (account_hash, date)")
    
    # Esquema
    parser.add_argument("--save_schema", help="Guardar esquema en JSON")
    parser.add_argument("--load_schema", help="Cargar esquema existente")
    
    # Opciones
    parser.add_argument("--normalize", choices=["l1", "l2"], 
                       help="Normalización de vectores")
    parser.add_argument("--include_account_hash", action="store_true", 
                       help="Incluir sin/cos del account_hash")
    
    # Campos de alta cardinalidad (con límite top-K)
    parser.add_argument("--cap_merchant_mcc", type=int, default=0, 
                       help="Top-K para merchant_mcc (0=desactivado)")
    parser.add_argument("--cap_acquirer_bin", type=int, default=0, 
                       help="Top-K para acquirer_bin (0=desactivado)")
    parser.add_argument("--cap_account_bin", type=int, default=0, 
                       help="Top-K para account_bin (0=desactivado)")

    args = parser.parse_args()

    # Cargar datos
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    

    # Configurar campos categóricos con límite
    capped = {}
    if args.cap_merchant_mcc > 0 and "merchant_mcc" in df.columns:
        df["merchant_mcc"] = df["merchant_mcc"].astype("Int64").astype("string")
        capped["merchant_mcc"] = args.cap_merchant_mcc
    
    if args.cap_acquirer_bin > 0 and "acquirer_bin" in df.columns:
        df["acquirer_bin"] = df["acquirer_bin"].astype("Int64").astype("string")
        capped["acquirer_bin"] = args.cap_acquirer_bin
    
    if args.cap_account_bin > 0 and "account_bin" in df.columns:
        df["account_bin"] = df["account_bin"].astype("string")
        capped["account_bin"] = args.cap_account_bin

    # Crear o cargar vectorizador
    if args.load_schema:
        vectorizer = TransactionVectorizer.load_schema(args.load_schema)
        vectorizer.include_account_hash = args.include_account_hash
        vectorizer.schema["include_account_hash"] = args.include_account_hash
    else:
        vectorizer = TransactionVectorizer(
            capped_categorical=capped if capped else None,
            include_account_hash=args.include_account_hash
        )
        vectorizer.fit(df)
        
        if args.save_schema:
            vectorizer.save_schema(args.save_schema)

    # Transformar
    X, feature_names = vectorizer.transform(df, normalize=args.normalize)

    # Guardar resultados
    np.save(args.out_vectors, X)
    
    with open(args.out_features, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2, ensure_ascii=False)
    
    meta_cols = [col for col in ["account_hash", "date"] if col in df.columns]
    if meta_cols:
        df[meta_cols].to_csv(args.out_meta, index=False)

    # Reporte
    print(f"✅ Procesadas {len(df)} transacciones")
    print(f"   Vectores: {args.out_vectors}")
    print(f"   Features: {args.out_features}")
    print(f"   Dimensión: {X.shape[1]}")
    
    if args.save_schema:
        print(f"   Esquema guardado: {args.save_schema}")
    if args.load_schema:
        print(f"   Esquema cargado: {args.load_schema}")


if __name__ == "__main__":
    main()
