# -*- coding: utf-8 -*-
"""
Vectorizador determinista de transacciones.

Convierte transacciones en vectores numéricos usando:
- Fechas → componentes cíclicos (sin/cos)
- Numéricos → escalado robusto
- Booleanos → 0/1
- Categóricos → one-hot encoding
"""
import json
import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# FUNCIONES AUXILIARES
# ==============================================================================

TRUE_VALS = {"true", "t", "1", "yes", "y", "si", "sí"}
FALSE_VALS = {"false", "f", "0", "no", "n"}


def convert_to_boolean(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Convierte una columna a booleano (0/1) y devuelve máscara de valores faltantes."""
    s_str = series.astype("string").str.lower()
    missing = s_str.isna()
    
    is_true = s_str.isin(TRUE_VALS)
    is_false = s_str.isin(FALSE_VALS)
    
    # Si no es claro, intentar como número
    numeric = pd.to_numeric(s_str, errors="coerce")
    is_true = is_true | (numeric == 1)
    is_false = is_false | (numeric == 0)
    
    result = pd.Series(0.0, index=series.index, dtype="float32")
    result[is_true] = 1.0
    
    missing = missing | ~(is_true | is_false)
    return result, missing.astype("float32")


def calculate_robust_params(series: pd.Series) -> Tuple[float, float]:
    """Calcula mediana e IQR para escalado robusto."""
    vals = pd.to_numeric(series, errors="coerce")
    median = np.nanmedian(vals)
    q1 = np.nanpercentile(vals, 25)
    q3 = np.nanpercentile(vals, 75)
    iqr = q3 - q1
    
    # Valores por defecto si hay problemas
    if not np.isfinite(median):
        median = 0.0
    if not np.isfinite(iqr) or iqr == 0:
        iqr = 1.0
    
    return float(median), float(iqr)


def apply_robust_scaling(series: pd.Series, median: float, iqr: float) -> Tuple[pd.Series, pd.Series]:
    """Aplica escalado robusto y devuelve máscara de faltantes."""
    vals = pd.to_numeric(series, errors="coerce")
    missing = vals.isna()
    scaled = (vals.fillna(median) - median) / iqr
    return scaled.astype("float32"), missing.astype("float32")


def encode_date_cyclic(series: pd.Series) -> Tuple[np.ndarray, List[str]]:
    """Convierte fechas en componentes cíclicos (sin/cos) para hora, día, mes."""
    dt = pd.to_datetime(series, errors="coerce", utc=False)
    missing = dt.isna().astype("float32")
    
    # Hora del día (0-23)
    hour = dt.dt.hour.fillna(0)
    hour_sin = np.sin(2 * np.pi * hour / 24).astype("float32")
    hour_cos = np.cos(2 * np.pi * hour / 24).astype("float32")
    
    # Día de semana (0=lunes, 6=domingo)
    weekday = dt.dt.weekday.fillna(0)
    weekday_sin = np.sin(2 * np.pi * weekday / 7).astype("float32")
    weekday_cos = np.cos(2 * np.pi * weekday / 7).astype("float32")
    
    # Mes del año (1-12)
    month = (dt.dt.month.fillna(1) - 1)
    month_sin = np.sin(2 * np.pi * month / 12).astype("float32")
    month_cos = np.cos(2 * np.pi * month / 12).astype("float32")
    
    features = np.column_stack([
        hour_sin, hour_cos, 
        weekday_sin, weekday_cos, 
        month_sin, month_cos, 
        missing.values
    ])
    
    names = [
        "date_hour_sin", "date_hour_cos",
        "date_weekday_sin", "date_weekday_cos",
        "date_month_sin", "date_month_cos",
        "date_missing"
    ]
    
    return features, names


def get_categories(series: pd.Series, max_categories: Optional[int] = None, 
                   known_categories: Optional[List[str]] = None, 
                   min_reserved: int = 10) -> List[str]:
    """
    Obtiene la lista de categorías para one-hot encoding.
    Siempre incluye "__UNK__" para valores desconocidos.
    Si hay muchas categorías, toma las más frecuentes y agrega "__OTHER__".
    Garantiza un mínimo de slots usando min_reserved (completa con __RESERVED_XX__).
    """
    if known_categories:
        categories = list(known_categories)
    else:
        vals = series.dropna().astype("string")
        counts = Counter(vals)
        
        if max_categories and len(counts) > max_categories:
            # Tomar las más frecuentes
            top = [cat for cat, _ in counts.most_common(max_categories)]
            categories = top + ["__OTHER__"]
        else:
            categories = sorted(list(counts.keys()))
    
    # Agregar desconocido si no existe
    if "__UNK__" not in categories:
        categories = ["__UNK__"] + categories
    
    # Garantizar mínimo de slots reservados para futuras categorías
    current_count = len(categories)
    if current_count < min_reserved:
        for i in range(current_count, min_reserved):
            categories.append(f"__RESERVED_{i:02d}__")
    
    return categories


def create_onehot_encoding(series: pd.Series, categories: List[str], 
                           prefix: str) -> Tuple[np.ndarray, List[str]]:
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


# ==============================================================================
# VECTORIZADOR PRINCIPAL
# ==============================================================================

class TransactionVectorizer:
    """
    Convierte transacciones en vectores numéricos.
    
    Campos por defecto:
    - Categóricos: merchant, merchant_country_alfa3, currency_alfa3_code, account_brand, 
                   device_channel, authentication_status, eci, protocol_version
    - Numéricos: amount, browser_screen_height, browser_screen_width
    - Booleanos: browser_javascript_enabled, browser_java_enabled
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
            if field in df.columns:
                median, iqr = calculate_robust_params(df[field])
                self.schema["robust_params"][field] = {"median": median, "iqr": iqr}
                feature_names.append(f"{field}_scaled")
                feature_names.append(f"{field}_missing")

        # 3) Booleanos
        for field in self.boolean_fields:
            if field in df.columns:
                feature_names.append(f"{field}_bool")
                feature_names.append(f"{field}_missing")

        # 4) Categóricos simples
        for field in self.categorical_fields:
            if field in df.columns:
                categories = get_categories(df[field])
                self.schema["categorical_maps"][field] = categories
                feature_names.extend([f"{field}={cat}" for cat in categories])

        # 5) Categóricos con límite
        for field, max_cats in self.capped_categorical.items():
            if field in df.columns:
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
        if self.date_field in df.columns:
            date_matrix, date_names = encode_date_cyclic(df[self.date_field])
            blocks.append(date_matrix)
            feature_names.extend(date_names)

        # Numéricos
        for field in self.numeric_fields:
            if field in df.columns and field in self.schema["robust_params"]:
                params = self.schema["robust_params"][field]
                scaled, missing = apply_robust_scaling(df[field], params["median"], params["iqr"])
                blocks.append(np.column_stack([scaled.values, missing.values]))
                feature_names.extend([f"{field}_scaled", f"{field}_missing"])

        # Booleanos
        for field in self.boolean_fields:
            if field in df.columns:
                bool_vals, missing = convert_to_boolean(df[field])
                blocks.append(np.column_stack([bool_vals.values, missing.values]))
                feature_names.extend([f"{field}_bool", f"{field}_missing"])

        # Categóricos simples
        for field, categories in self.schema["categorical_maps"].items():
            if field in df.columns:
                matrix, names = create_onehot_encoding(df[field], categories, field)
                blocks.append(matrix)
                feature_names.extend(names)

        # Categóricos con límite
        for field, categories in self.schema["capped_maps"].items():
            if field in df.columns:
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
        if not blocks:
            raise ValueError("No se pudieron generar vectores: verifica los campos del esquema")
        
        X = np.hstack(blocks).astype("float32")

        # Normalización
        if normalize:
            if normalize.lower() == "l2":
                X = normalize_l2(X)
            elif normalize.lower() == "l1":
                row_sum = np.abs(X).sum(axis=1, keepdims=True) + 1e-12
                X = X / row_sum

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
