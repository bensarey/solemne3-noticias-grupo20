Dashboard Interactivo — Predicción de Popularidad en Noticias Online (Grupo 20)
================================================================================

Proyecto grupal para la Solemne III de Introducción a la Ciencia de Datos
Universidad San Sebastián

Integrantes (Grupo 20)
----------------------
- Alonso González Martínez
- Enzo Morello Palacios
- Sebastián Reyes Luengo
- Benjamín Sáez Reyes
- Bastián Salas Vera

Descripción
-----------
Aplicación web desarrollada en Python con Streamlit y Plotly para apoyar al
Editor jefe de contenidos digitales a priorizar artículos con potencial de alta
popularidad (>= 1.400 compartidos) antes de su publicación, utilizando un modelo
Random Forest entrenado bajo la metodología CRISP-DM sobre una muestra
estratificada del 80% (random_state=20) del dataset Online News Popularity
(UCI ID 332, DOI: 10.24432/C5NS3V).

URL pública
-----------
- Dashboard desplegado: https://noticias-grupo20.streamlit.app
- Repositorio GitHub: https://github.com/bensarey/solemne3-noticias-grupo20

Estructura del repositorio
--------------------------
- app.py: aplicación principal de Streamlit.
- modelo_pipeline.joblib: pipeline entrenado (imputación por mediana + Random Forest ajustado).
- datos_dashboard.csv: conjunto de prueba con probabilidades y variables de exploración.
- resumen_modelo.json: métricas de evaluación, matriz de confusión, importancias y medianas de entrenamiento.
- ejemplo_nuevos_registros.csv: plantilla de prueba con 5 registros reales del conjunto de prueba.
- requirements.txt: dependencias de Python.

Ejecución local
---------------
1. Clonar o descargar el repositorio:
   git clone https://github.com/bensarey/solemne3-noticias-grupo20.git
   cd solemne3-noticias-grupo20

2. (Opcional) Crear y activar un entorno virtual:
   python -m venv .venv
   Windows: .venv\Scripts\activate
   Linux / macOS: source .venv/bin/activate

3. Instalar dependencias:
   pip install -r requirements.txt

4. Ejecutar la aplicación:
   streamlit run app.py

La aplicación se abrirá automáticamente en http://localhost:8501.
