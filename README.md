Proyecto RBA+ (Risk-Based Authentication) con Milvus

Este proyecto es una implementación de un sistema de autenticación basada en riesgo (RBA) que utiliza clustering (K-Means) para crear "siluetas de comportamiento" y una base de datos vectorial (Milvus) para la inferencia en tiempo real.

El sistema funciona en dos fases:

Entrenamiento (Batch): Un proceso (simulado en 01_train_and_insert.py) que toma transacciones históricas, las vectoriza, ejecuta K-Means para encontrar centroides ("siluetas") y las almacena en Milvus.

Inferencia (Tiempo Real): Un servicio FastAPI (02_run_inference.py) que recibe transacciones vía HTTP, las vectoriza y las compara contra las "siluetas" de ese cliente en Milvus para tomar una decisión (CONFIABLE, DESAFIAR).

Estructura del Proyecto

docker-compose.yml: Archivo para levantar una instancia local de Milvus (standalone).

requirements.txt: Dependencias de Python.

rba_plus_system/: Paquete de Python que contiene la lógica principal.

vectorizer.py: Serializa transacciones y obtiene embeddings desde Gemini.

milvus_connector.py: Contiene funciones para conectarse a Milvus, crear colecciones, e insertar/consultar vectores.

01_train_and_insert.py: Script para simular el entrenamiento. Carga datos de ejemplo, entrena el vectorizador, crea la colección en Milvus e inserta los centroides de ejemplo.

02_run_inference.py: Servicio FastAPI que expone un endpoint para procesar transacciones en tiempo real.

Pasos de Instalación y Ejecución (Ubuntu)

1. Crear y Activar Entorno Virtual

En la raíz del proyecto, ejecuta:

# 1. Crear el entorno virtual (llamado 'venv')

python3 -m venv venv

# 2. Activar el entorno

source venv/bin/activate

# (Para desactivar, simplemente escribe: deactivate)

2. Instalar Dependencias

Asegúrate de que tu entorno virtual esté activado:

# Instalar todas las bibliotecas necesarias

pip install -r requirements.txt

# Define la clave usada por Gemini

export GEMINI_API_KEY="tu_clave"

3. Ejecutar el Proyecto

Sigue estos pasos en orden:

# PASO 1: Levantar la base de datos Milvus

# (Esto se ejecuta en una terminal separada o en segundo plano)

sudo docker compose up -d

# Espera 1-2 minutos a que Milvus inicie.

# Puedes verificar con: sudo docker compose ps

# PASO 2: Generar embeddings de ejemplo y cargar siluetas

# Este script crea la colección en Milvus y guarda los centroides de ejemplo.

python 01_train_and_insert.py

# PASO 3: Iniciar la API de inferencia (FastAPI)

# Arranca el servicio HTTP en http://localhost:8000

python 02_run_inference.py

# También puedes usar uvicorn directamente:

# uvicorn 02_run_inference:app --host 0.0.0.0 --port 8000

# PASO 4: Consumir la API

# Verificar estado

curl http://localhost:8000/health

# Enviar una transacción de ejemplo

curl -X POST http://localhost:8000/inference \
 -H "Content-Type: application/json" \
 -d '{
"accountHash": "CLIENTE_A",
"amount": 112.0,
"currency": "USD",
"merchant_category": "electronics",
"user_ip_country": "US",
"time_of_day": "07:00:00",
"device_type": "mobile",
"billing_address_match": true
}'

# PASO 5 (Opcional): Bajar Milvus

# Cuando termines de trabajar, puedes detener los contenedores:

sudo docker-compose down

# simular_transaccion normal

tx_normal = {
"accountHash": "CLIENTE_A",
"amount": 110.0,
"currency": "USD",
"merchant_category": "electronics",
"user_ip_country": "US",
"time_of_day": "15:00:00",
"device_type": "mobile",
"billing_address_match": true
}

# simular_transaccion anormal

tx_anomala = {
"accountHash": "CLIENTE_A",
"amount": 2500.0,
"currency": "USD",
"merchant_category": "jewelry",
"user_ip_country": "MX",
"time_of_day": "03:00:00",
"device_type": "tablet",
"billing_address_match": true
}
