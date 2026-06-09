Rol y Contexto:
Actúa como un equipo de Científicos de Datos Senior y Economistas Cuantitativos. Necesito que desarrolles el código completo en Python (formato para Jupyter Notebook) y los esquemas para un informe ejecutivo y una presentación, basados en un proyecto de análisis de series temporales macroeconómicas y financieras.

Objetivo del Proyecto:
Aplicar y comparar modelos predictivos (Holt-Winters, ARIMA, Prophet y LSTM) sobre series temporales para evaluar su cointegración, capacidad predictiva e interpretabilidad económica.

Requisito crítico de datos:
El conjunto de datos debe tener un mínimo de 10,000 registros. Dado que usaremos yfinance, debes descargar datos con frecuencia horaria (interval='1h') de los últimos 2 años para asegurar que superemos los 10,000 registros. Las series seleccionadas serán: Bitcoin (BTC-USD) vs S&P 500 (SPY) para explorar la hipótesis de si Bitcoin actúa como un activo de riesgo correlacionado con el mercado bursátil o como un refugio de valor independiente.

Librerías a utilizar:
pandas, numpy, yfinance, statsmodels, pmdarima, sklearn, prophet, tensorflow.keras (para LSTM), matplotlib, seaborn.

Instrucciones de Ejecución:
Vamos a trabajar paso a paso para asegurar que el código sea limpio, comentado y funcional. No pases al siguiente paso hasta que yo te lo indique.

Paso 1: Extracción de Datos, EDA y Cointegración
Escribe el código Python para:

Descargar los datos horarios de BTC-USD y SPY usando yfinance asegurando >10,000 filas. Tratar valores nulos y sincronizar los índices temporales.

Realizar visualizaciones exploratorias (gráficos de línea y distribuciones).

Aplicar el Test de Dickey-Fuller Aumentado (ADF) para verificar estacionariedad.

Aplicar el Test de Cointegración de Engle-Granger e imprimir la interpretación económica de los resultados.

Nota para la IA: ¿Entendiste el contexto? Si es así, por favor genera únicamente el código correspondiente al Paso 1.

📝 Cómo continuar la conversación con la IA:
Una vez que la IA te devuelva el código del Paso 1, continuarás dándole los siguientes prompts, uno por uno:

Prompt para el Paso 2: Modelos Clásicos
"Excelente. Ahora avanza con el Paso 2: Modelos clásicos de predicción. Genera el código para aplicar Holt-Winters (evaluando tendencia y estacionalidad) y ARIMA/SARIMA (usando pmdarima.auto_arima). Entrena ambos modelos usando un split de train/test. Genera predicciones a 6 periodos (6 horas en este caso), evalúa el error predictivo en el test set y visualiza los residuales."

Prompt para el Paso 3: Machine Learning (Prophet)
"Perfecto. Ahora vamos con el Paso 3a: Modelo Prophet. Implementa prophet para la serie de Bitcoin. Asegúrate de descomponer la serie mostrando la tendencia y la estacionalidad diaria/semanal. Calcula las métricas de desempeño (MSE, MAE, RMSE) comparando predicciones vs datos reales del conjunto de test."

Prompt para el Paso 4: Deep Learning (LSTM)
"Muy bien. Ahora el Paso 3b: Red Neuronal LSTM. Prepara los datos escalándolos con MinMaxScaler. Crea una función para generar ventanas de tiempo (sliding windows). Construye y entrena un modelo LSTM secuencial básico en Keras. Valida el modelo y calcula las mismas métricas de error (MSE, RMSE, MAE)."

Prompt para el Paso 5: Comparación y Reportes
"Finalmente, consolida los resultados. Escribe el código para imprimir una tabla comparativa con las métricas (MSE, RMSE, MAE) de los 4 modelos.
Además, redacta en formato Markdown el esquema del Informe Ejecutivo (max 4 páginas) y la estructura de diapositivas para la Presentación, abordando:

¿Qué modelo captó mejor los patrones?

¿Cuál es más útil para decisiones de inversión real?

Ventajas de Prophet vs LSTM."

💡 Recomendaciones adicionales para tu proyecto:
Prophet vs fbprophet: Dependiendo de tu entorno (y versión de Python), instalar prophet suele ser más fácil hoy en día que la antigua librería fbprophet. El código generado debería usar from prophet import Prophet.

LSTM y Recursos: Entrenar una LSTM con 10,000 registros puede tardar un poco en una computadora local. Si usas Google Colab, asegúrate de activar la aceleración por GPU (Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU) para que el entrenamiento de las épocas sea mucho más rápido.