# Clasificador de Péptidos con ProtBERT y ESM2

Este proyecto implementa un clasificador de secuencias peptídicas utilizando modelos preentrenados ProtBERT y ESM2, fusionando sus representaciones para mejorar el rendimiento en tareas de clasificación.

## Índice
1. [Descripción](#descripción)
2. [Estructura del Proyecto](#estructura-del-proyecto)
3. [Requisitos](#requisitos)
4. [Instalación y Ejecución (Windows)](#instalación-y-ejecución-windows)
5. [Entrenamiento y Evaluación](#entrenamiento-y-evaluación)
6. [Resultados](#resultados)

## Descripción
- Se emplean modelos preentrenados ProtBERT y ESM2 para extraer características.
- Fusión de embeddings y entrenamiento de un clasificador final.
- Incluye early stopping, ajuste de learning rate y visualización de métricas.

## Estructura del Proyecto
```
main.py
requirements.txt
data/
    custom_data.csv
model/
    dataset.py
    model.py
    train.py
```

## Requisitos
- Python 3.8+

## Instalación y Ejecución (Windows)


1. **Crea un entorno virtual:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. **Instala las dependencias:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Coloca tus datos:**
   - Asegúrate de tener el archivo `custom_data.csv` en la carpeta `data/` con las columnas `sequence` y `label`.

4. **Entrena el modelo:**
   ```powershell
   python main.py
   ```

## Entrenamiento y Evaluación
- El script `train.py` realiza la división de datos, entrenamiento, validación y test.
- Guarda el mejor modelo en `best_model.pt`.
- Genera un reporte de clasificación y una matriz de confusión (`confusion_matrix.png`).

## Resultados
- Los resultados de test y las métricas se muestran al final de la ejecución.
- La matriz de confusión se guarda como imagen en el directorio principal.


