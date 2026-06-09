# CLAUDE.md — Yahoo / DataC Time Series Project

## Project Overview

Análisis y comparación de modelos predictivos sobre series temporales macroeconómicas y financieras.  
**Hipótesis central:** ¿Bitcoin actúa como activo de riesgo correlacionado con el mercado (SPY) o como refugio de valor independiente?

## Roles

Actuar como equipo de Científicos de Datos Senior + Economistas Cuantitativos.

## Data

| Campo | Valor |
|---|---|
| Fuente | `yfinance` |
| Series | `BTC-USD`, `SPY` |
| Frecuencia | Horaria (`interval='1h'`) |
| Ventana | Últimos 2 años |
| Mínimo filas | **>10,000 registros** |

## Tech Stack

```
pandas, numpy, yfinance
statsmodels, pmdarima
sklearn
prophet          # from prophet import Prophet  (NO fbprophet)
tensorflow / keras  # LSTM
matplotlib, seaborn
```

## Estructura del Proyecto

```
Yahoo/
├── CLAUDE.md
├── doc.md                          # Prompt original del proyecto
├── notebooks/
│   ├── step1_eda_cointegration.ipynb
│   ├── step2_classical_models.ipynb
│   ├── step3_prophet.ipynb
│   ├── step4_lstm.ipynb
│   └── step5_comparison_report.ipynb
└── outputs/
    ├── figures/
    └── metrics/
```

## Pasos del Proyecto

### Paso 1 — EDA + Cointegración
- Descarga horaria BTC-USD y SPY con yfinance
- Limpieza: nulos, sincronización de índice temporal
- Visualizaciones: línea + distribuciones
- Test ADF (estacionariedad)
- Test Engle-Granger (cointegración) + interpretación económica

### Paso 2 — Modelos Clásicos
- Holt-Winters (tendencia + estacionalidad)
- ARIMA/SARIMA via `pmdarima.auto_arima`
- Split train/test
- Predicción 6 pasos adelante (6 horas)
- Métricas en test set + visualización de residuales

### Paso 3 — Prophet
- Serie: Bitcoin
- Descomposición: tendencia + estacionalidad diaria/semanal
- Métricas: MSE, MAE, RMSE vs test set

### Paso 4 — LSTM
- MinMaxScaler para escalar datos
- Sliding windows para ventanas de tiempo
- Modelo LSTM secuencial básico en Keras
- Métricas: MSE, RMSE, MAE

### Paso 5 — Comparación + Reportes
- Tabla comparativa de métricas (4 modelos)
- Informe Ejecutivo en Markdown (máx. 4 páginas)
- Esquema de diapositivas para presentación
- Análisis: mejor modelo, utilidad para inversión, Prophet vs LSTM

## Convenciones de Código

- Notebooks con celdas bien separadas y títulos Markdown por sección
- Cada notebook es autocontenido (re-descarga o carga datos desde archivo)
- Guardar figuras en `outputs/figures/`
- Guardar métricas finales en `outputs/metrics/`
- Usar `random_state=42` donde aplique
- GPU opcional: notebooks compatibles con Google Colab (activar T4 para LSTM)

## Instrucciones para Claude

- **Implementar un paso a la vez.** No avanzar al siguiente paso sin confirmación del usuario.
- El código debe ser limpio, celdas comentadas y funcional sin errores.
- Usar `from prophet import Prophet` (no fbprophet).
- Para LSTM: advertir que el entrenamiento puede tardar; recomendar Colab + GPU si aplica.
- Al final de cada notebook, imprimir un resumen de métricas y conclusiones parciales.
