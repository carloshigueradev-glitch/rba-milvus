import pandas as pd
import json
import numpy as np

# Ruta al archivo CSV de entrada
input_csv = "bq-test_01.csv"

# Tamaño del conjunto de prueba (últimos registros)
test_size = 20

# Rutas a los archivos JSON de salida
train_output_json = "train_data.json"
test_output_json = "test_data.json"

# Lista de columnas que quieres extraer
columnas_relevantes = [
    "server_tx_id", "account_hash", "date", "amount", "currency_alfa3_code",
    "manager", "merchant", "merchant_mcc", "merchant_country_alfa3",
    "device_channel", "authentication_status", "eci", "protocol_version",
    "acquirer_bin", "browser_user_agent", "browser_language", "browser_tz",
    "browser_screen_height", "browser_screen_width", "browser_javascript_enabled",
    "browser_java_enabled", "browser_ip", "account_brand", "account_bin"
]

# Leer CSV
df = pd.read_csv(input_csv, usecols=columnas_relevantes)

# Reemplazar NaN, NaT e infinitos por None
df = df.replace({np.nan: None, np.inf: None, -np.inf: None})

# Separar últimos registros para test y el resto para train
test_count = min(test_size, len(df))
test_df = df.tail(test_count)
train_df = df.iloc[:-test_count] if test_count < len(df) else df.iloc[0:0]

# Convertir a lista de dicts
train_transactions = train_df.to_dict(orient='records')
test_transactions = test_df.to_dict(orient='records')

# Asignar etiquetas de tipo al conjunto de entrenamiento
if train_transactions:
    rng = np.random.default_rng()
    labels = rng.choice(
        ["safe_centroid", "fraud_centroid"],
        size=len(train_transactions),
        p=[0.7, 0.3]
    )
    for transaction, label in zip(train_transactions, labels):
        transaction["type"] = label

# Guardar en JSON
with open(train_output_json, "w", encoding="utf-8") as f:
    json.dump(train_transactions, f, indent=4, ensure_ascii=False)

with open(test_output_json, "w", encoding="utf-8") as f:
    json.dump(test_transactions, f, indent=4, ensure_ascii=False)

print(f"✅ Archivo JSON generado con {len(train_transactions)} transacciones de entrenamiento: {train_output_json}")
print(f"✅ Archivo JSON generado con {len(test_transactions)} transacciones de prueba: {test_output_json}")
