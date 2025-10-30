# -*- coding: utf-8 -*-
"""
Ejemplos prácticos de cómo usar TransactionVectorizer.

Demuestra cómo:
1. Cargar datos de transacciones
2. Entrenar el vectorizador
3. Transformar nuevas transacciones
4. Guardar/cargar esquemas
"""
import json
import numpy as np
import pandas as pd
from transform import TransactionVectorizer


# ==============================================================================
# EJEMPLO 1: Vectorizar una transacción individual
# ==============================================================================

def example_single_transaction():
    """Vectoriza una única transacción."""
    print("\n" + "="*70)
    print("EJEMPLO 1: Vectorizar una transacción individual")
    print("="*70)
    
    # Transacción de ejemplo
    transaction = {
        "manager": "test",
        "merchant": "test_01",
        "acquirer_bin": 12345678901,
        "merchant_mcc": 1234.0,
        "date": "2021-06-25 11:10:00",
        "account_brand": "mastercard",
        "account_bin": "555555xx",
        "account_hash": "0d991303d61331e04ed7db8ba015b5846e53eda55f5ea789226e035e1276ae48",
        "protocol_version": "2.2.0",
        "device_channel": "BRW",
        "amount": 20.0,
        "authentication_status": "Y",
        "eci": "02",
        "browser_ip": None,
        "browser_java_enabled": None,
        "browser_language": None,
        "browser_screen_height": None,
        "browser_screen_width": None,
        "browser_tz": None,
        "browser_user_agent": None,
        "browser_javascript_enabled": None,
        "merchant_country_alfa3": "ESP",
        "currency_alfa3_code": "EUR"
    }
    
    # Convertir a DataFrame para procesamiento
    df_single = pd.DataFrame([transaction])
    
    # Crear vectorizador con configuración por defecto
    vectorizer = TransactionVectorizer()
    
    # Entrenar con la transacción (en producción: entrenar con dataset histórico)
    vectorizer.fit(df_single)
    
    # Transformar
    X, feature_names = vectorizer.transform(df_single)
    
    print(f"\nTransacción procesada:")
    print(f"  Merchant: {transaction['merchant']}")
    print(f"  Amount: {transaction['amount']}")
    print(f"  Date: {transaction['date']}")
    
    print(f"\nVectorización:")
    print(f"  Dimensión: {X.shape[1]}")
    print(f"  Vector (primeros 10): {X[0, :10]}")
    print(f"  Características (primeras 5): {feature_names[:5]}")


# ==============================================================================
# EJEMPLO 2: Entrenar con múltiples transacciones y guardar esquema
# ==============================================================================

def example_train_and_save():
    """Entrena con múltiples transacciones y guarda el esquema."""
    print("\n" + "="*70)
    print("EJEMPLO 2: Entrenar vectorizador y guardar esquema")
    print("="*70)
    
    # Dataset de entrenamiento (varias transacciones)
    training_data = [
        {
            "merchant": "test_01",
            "merchant_country_alfa3": "ESP",
            "currency_alfa3_code": "EUR",
            "account_brand": "mastercard",
            "device_channel": "BRW",
            "authentication_status": "Y",
            "eci": "02",
            "protocol_version": "2.2.0",
            "amount": 20.0,
            "browser_javascript_enabled": True,
            "browser_java_enabled": False,
            "date": "2021-06-25 11:10:00",
            "account_hash": "hash_001"
        },
        {
            "merchant": "test_02",
            "merchant_country_alfa3": "USA",
            "currency_alfa3_code": "USD",
            "account_brand": "visa",
            "device_channel": "MOB",
            "authentication_status": "N",
            "eci": "05",
            "protocol_version": "2.1.0",
            "amount": 150.50,
            "browser_javascript_enabled": True,
            "browser_java_enabled": False,
            "date": "2021-06-26 15:30:00",
            "account_hash": "hash_002"
        },
        {
            "merchant": "test_03",
            "merchant_country_alfa3": "GBR",
            "currency_alfa3_code": "GBP",
            "account_brand": "amex",
            "device_channel": "BRW",
            "authentication_status": "Y",
            "eci": "02",
            "protocol_version": "2.2.0",
            "amount": 95.99,
            "browser_javascript_enabled": False,
            "browser_java_enabled": False,
            "date": "2021-06-27 09:45:00",
            "account_hash": "hash_003"
        }
    ]
    
    df_train = pd.DataFrame(training_data)
    
    # Crear vectorizador
    vectorizer = TransactionVectorizer()
    
    # Entrenar
    vectorizer.fit(df_train)
    
    # Transformar
    X_train, feature_names = vectorizer.transform(df_train)
    
    print(f"\nEntrenamiento completado:")
    print(f"  Transacciones: {len(df_train)}")
    print(f"  Dimensión de vector: {X_train.shape[1]}")
    print(f"  Características: {len(feature_names)}")
    
    # Guardar esquema
    schema_path = "training_schema.json"
    vectorizer.save_schema(schema_path)
    print(f"\n✅ Esquema guardado: {schema_path}")
    
    return schema_path


# ==============================================================================
# EJEMPLO 3: Cargar esquema y transformar nuevas transacciones
# ==============================================================================

def example_load_and_transform(schema_path: str):
    """Carga un esquema guardado y transforma nuevas transacciones."""
    print("\n" + "="*70)
    print("EJEMPLO 3: Cargar esquema y transformar nuevas transacciones")
    print("="*70)
    
    # Nueva transacción
    new_transaction = {
        "merchant": "test_04",
        "merchant_country_alfa3": "FRA",
        "currency_alfa3_code": "EUR",
        "account_brand": "mastercard",
        "device_channel": "APP",
        "authentication_status": "Y",
        "eci": "02",
        "protocol_version": "2.2.0",
        "amount": 75.25,
        "browser_javascript_enabled": True,
        "browser_java_enabled": False,
        "date": "2021-06-28 16:20:00",
        "account_hash": "hash_004"
    }
    
    df_new = pd.DataFrame([new_transaction])
    
    # Cargar vectorizador con esquema guardado
    vectorizer = TransactionVectorizer.load_schema(schema_path)
    
    # Transformar
    X_new, feature_names = vectorizer.transform(df_new)
    
    print(f"\nNueva transacción transformada:")
    print(f"  Merchant: {new_transaction['merchant']}")
    print(f"  Amount: {new_transaction['amount']}")
    print(f"  Vector dimension: {X_new.shape[1]}")
    print(f"  Vector (primeros 10): {X_new[0, :10]}")



# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    # Ejecutar ejemplos
    example_single_transaction()
    # schema_path = example_train_and_save()
    # example_load_and_transform(schema_path)
