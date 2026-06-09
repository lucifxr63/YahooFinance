# Análisis de Series Temporales: BTC-USD vs SPY

Proyecto universitario de Ciencia de Datos. Comparación de modelos predictivos sobre series temporales financieras horarias, explorando la hipótesis de si **Bitcoin actúa como activo de riesgo correlacionado con el mercado bursátil o como refugio de valor independiente**.

---

## Hipótesis Central

> *¿El precio de Bitcoin (BTC-USD) está correlacionado con el S&P 500 (SPY), o se mueve de forma independiente?*

---

## Resultados Principales

| Métrica | Resultado |
|---|---|
| Correlación Pearson BTC-SPY (retornos horarios) | **0.093** — correlación débil |
| Cointegración Engle-Granger (p-value) | **0.92 / 0.97** — NO cointegradas |
| Mejor modelo predictivo (MAPE) | **ARIMA(0,1,0) — 0.34%** |
| Conclusión | BTC actúa como activo **independiente** del mercado |

### Comparativa de modelos (test set: 500 horas)

| Modelo | RMSE (USD) | MAE (USD) | MAPE (%) | Ranking |
|---|---|---|---|---|
| **ARIMA(0,1,0)** | **~341** | **~232** | **~0.34%** | 🥇 |
| LSTM | Variable | Variable | Variable | 🥈 |
| Prophet | ~6,127 | ~5,805 | ~8.07% | 🥉 |
| Holt-Winters | ~8,013 | ~5,571 | ~8.56% | 4° |

> ARIMA(0,1,0) equivale a un **random walk**: el mejor predictor del precio en t+1 es el precio en t. Resultado consistente con la Hipótesis de Mercados Eficientes (EMH) en su forma débil.

---

## Estructura del Proyecto

```
YahooFinance/
├── doc.md                          # Enunciado original del proyecto
├── CLAUDE.md                       # Contexto y convenciones del proyecto
├── notebooks/
│   ├── step1_eda_cointegration.ipynb    # Datos, EDA, ADF, Engle-Granger
│   ├── step2_classical_models.ipynb    # Holt-Winters + ARIMA
│   ├── step3_prophet.ipynb             # Modelo Prophet
│   ├── step4_lstm.ipynb                # Red neuronal LSTM (Keras)
│   └── step5_comparison_report.ipynb  # Tabla comparativa + Informe + Presentación
└── outputs/
    ├── figures/                    # 23 gráficos PNG generados
    └── metrics/                    # CSVs de métricas por paso
```

---

## Instalación

### Requisitos
- Python 3.12 (TensorFlow no soporta Python 3.14+)
- ~2 GB de espacio en disco para el entorno virtual

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/lucifxr63/YahooFinance.git
cd YahooFinance

# 2. Crear entorno virtual con Python 3.12
py -3.12 -m venv .venv

# 3. Activar entorno (Windows)
.venv\Scripts\activate

# 4. Instalar dependencias
pip install numpy pandas matplotlib seaborn yfinance statsmodels pmdarima scikit-learn prophet tensorflow ipykernel jupyter

# 5. Registrar el kernel de Jupyter
python -m ipykernel install --user --name datac-yahoo --display-name "Python 3.12 (DataC-Yahoo)"
```

### Abrir notebooks

```bash
jupyter lab
```

Seleccionar el kernel **"Python 3.12 (DataC-Yahoo)"** en cada notebook.

---

## Pipeline — Paso a Paso

### Paso 1 — EDA y Cointegración (`step1_eda_cointegration.ipynb`)

**Datos:**
- Descarga horaria de BTC-USD y SPY vía `yfinance` (últimos 2 años, `interval='1h'`)
- BTC: 24/7 con timezone UTC · SPY: horario de mercado con timezone America/New_York
- Solución de sincronización: ambas series convertidas a UTC naive + forward-fill de SPY en horas fuera de mercado
- Resultado: **17,449 registros** limpios

**Análisis:**
- Visualización de series de precios y retornos logarítmicos
- Distribución de retornos (kurtosis, skewness, KDE vs Normal)
- Correlación de Pearson + scatter + correlación rodante (ventana 240h)
- Test ADF sobre niveles, primeras diferencias y log-retornos
- Test de Cointegración Engle-Granger (ambas direcciones)

**Output clave:**
```
Correlación BTC-SPY : 0.093
ADF niveles         : I(1) — NO estacionarios
ADF diferencias     : I(0) — estacionarios
Engle-Granger       : p = 0.92 → NO cointegradas
```

---

### Paso 2 — Modelos Clásicos (`step2_classical_models.ipynb`)

**Split:** 16,949 train / 500 test

**Holt-Winters (ExponentialSmoothing):**
- Tendencia aditiva + estacionalidad aditiva con período m=24 (patrón diario)
- Predicción de 500 pasos sobre el test set
- Análisis de residuales + test Ljung-Box

**ARIMA / SARIMA (pmdarima.auto_arima):**
- Búsqueda automática de órdenes (p,d,q) con `stepwise=True`, `d=1`
- Entrenado sobre los últimos 3,000 puntos del train para agilizar la búsqueda
- Rolling 1-step-ahead sobre el test completo (actualización online con `.update()`)
- Orden seleccionado: **ARIMA(0,1,0)**

**Predicción 6h adelante:** ambos modelos generan forecast fuera de muestra.

---

### Paso 3 — Prophet (`step3_prophet.ipynb`)

**Configuración:**
- `seasonality_mode='multiplicative'` (BTC tiene varianza escalada al precio)
- Estacionalidad diaria y semanal activadas
- `changepoint_prior_scale=0.05` para flexibilidad de tendencia controlada
- Intervalo de confianza del 95%

**Outputs:**
- Predicción sobre test set con banda de incertidumbre
- Descomposición de la serie: tendencia + estacionalidad diaria + estacionalidad semanal
- Gráfico de changepoints (top 5 cambios estructurales de tendencia)
- Predicción 6h fuera de muestra con intervalos [yhat_lower, yhat_upper]

---

### Paso 4 — LSTM (`step4_lstm.ipynb`)

**Preprocesamiento:**
- `MinMaxScaler` ajustado **solo en train** (evitar data leakage al test)
- Sliding windows de 24 horas: cada muestra X es una ventana de 24 precios, y es el precio siguiente

**Arquitectura:**
```
LSTM(64, return_sequences=True)
Dropout(0.2)
LSTM(32, return_sequences=False)
Dropout(0.2)
Dense(16, activation='relu')
Dense(1)
```

**Entrenamiento:**
- Optimizer: Adam (lr=0.001)
- Loss: MSE
- `EarlyStopping(patience=5, restore_best_weights=True)`
- `ReduceLROnPlateau(factor=0.5, patience=3)`
- Máximo 30 épocas, validación 10% del train

**Predicción multi-paso (6h):** rollout iterativo — cada predicción se usa como entrada del siguiente paso.

> Para acelerar el entrenamiento: activar GPU en Google Colab (`Entorno de ejecución → T4 GPU`).

---

### Paso 5 — Comparación y Reportes (`step5_comparison_report.ipynb`)

- Carga automática de los CSVs de métricas de los pasos 2, 3 y 4
- Tabla comparativa ordenada por RMSE
- Gráfico de barras (RMSE / MAE / MAPE por modelo)
- Gráfico de radar con desempeño relativo normalizado
- **Informe Ejecutivo** completo en Markdown (7 secciones)
- **Esquema de 12 diapositivas** para presentación

---

## Librerías Utilizadas

| Categoría | Librerías |
|---|---|
| Datos | `pandas`, `numpy`, `yfinance` |
| Estadística | `statsmodels`, `pmdarima` |
| Machine Learning | `scikit-learn` |
| Deep Learning | `tensorflow`, `keras` |
| Prophet | `prophet` |
| Visualización | `matplotlib`, `seaborn` |

---

## Decisiones Técnicas Destacadas

**Sincronización BTC-SPY:** BTC opera 24/7 en UTC; SPY opera en horario de mercado en America/New_York. La solución fue convertir ambos índices a UTC naive y aplicar `ffill()` a SPY, manteniendo los ~17,000 registros horarios de BTC como base.

**ARIMA sobre submuestra:** `auto_arima` se ejecutó sobre los últimos 3,000 puntos del train para reducir tiempo de cómputo sin sacrificar representatividad de la búsqueda de hiperparámetros.

**Escalado sin data leakage:** `MinMaxScaler.fit()` se aplica exclusivamente sobre el train set. El test se transforma con `scaler.transform()` (sin re-ajustar), garantizando que el modelo no ve información futura durante el entrenamiento.

---

## Interpretación Económica

El resultado ARIMA(0,1,0) — un **random walk** — junto con la ausencia de cointegración con SPY, lleva a dos conclusiones:

1. **Bitcoin es un activo financieramente independiente.** Su precio no tiene relación de equilibrio de largo plazo con el mercado de acciones. Esto lo convierte en un instrumento de diversificación genuina para portafolios institucionales.

2. **El mercado de BTC es eficiente en forma débil.** La información contenida en los precios pasados ya está incorporada en el precio actual. Los modelos que intentan explotar patrones (Holt-Winters, Prophet) no mejoran al predictor naïve.

Para uso práctico: **ARIMA como baseline operacional** (velocidad + precisión) y **Prophet como herramienta de gestión de riesgo** (intervalos de confianza + detección de cambios de régimen).
