# Integración con rba-vectorizer

Este proyecto ahora utiliza `rba-vectorizer` como paquete externo independiente.

## Instalación

1. **Instalar el paquete vectorizer:**
```bash
pip install -e ../rba-vectorizer
```

2. **Instalar dependencias del proyecto:**
```bash
pip install -r requirements.txt
```

## Estructura

```
rba+/
├── rba-vectorizer/          # Paquete independiente
│   ├── setup.py
│   └── rba_vectorizer/
│       ├── __init__.py
│       ├── model.py
│       └── transaction_vectorizer.py
│
└── rba-milvus/              # Proyecto principal
    ├── requirements.txt     # Incluye -e ../rba-vectorizer
    ├── rba_plus_system/
    │   ├── processor_transaction.py  # Usa rba_vectorizer
    │   └── milvus_connector.py
    ├── 01_train_and_insert.py
    └── 02_run_inference.py
```

## Uso

El paquete `rba_vectorizer` se importa automáticamente en `processor_transaction.py`:

```python
from rba_vectorizer import TransactionVectorizer

# El resto del código permanece igual
vectorizer = TransactionVectorizer()
vectorizer.fit(df_train)
```

## Ventajas

- ✅ **Separación de responsabilidades**: El vectorizador es independiente
- ✅ **Reutilizable**: Se puede usar en otros proyectos
- ✅ **Modo editable**: Los cambios se reflejan automáticamente
- ✅ **Versionable**: Cada paquete tiene su propio repositorio git
