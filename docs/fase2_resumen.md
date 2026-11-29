# Fase 2 · Resumen del pipeline de forecasting (Predict Future Sales)

Pipeline de preprocesamiento, entrenamiento e inferencia para predecir `item_cnt_month` (ventas mensuales por par tienda-producto) en noviembre de 2015 (mes 34). Métrica: RMSE.

## Notebooks y artefactos

| Paso | Notebook | Salida |
|---|---|---|
| Exploración de variables | `notebooks/02_feature_exploration.ipynb` | Especificación escrita de variables, lags y transformaciones |
| Pipeline de preprocesamiento | `notebooks/03_feature_creation.ipynb` | `models/preprocessing_pipeline.pkl` (12.7 MB) |
| Entrenamiento y tuning | `notebooks/04_model_training_n_tunning.ipynb` | `models/full_pipeline.pkl` (16.4 MB), `reports/tables/model_results.csv` |
| Inferencia | `notebooks/05_inference_calculation.ipynb` | `outputs/submission.csv` (214,200 filas) |

Los `.pkl` y el submission están excluidos de git (`.gitignore`) y se regeneran ejecutando los notebooks 03 → 04 → 05 con los CSV en `data/raw/`. La lógica reutilizable (grid, `Mapper`, `LagFeatureBuilder`, `Winsorizer` y el ensamblado del pipeline) vive en `eda_predict_future_sales/features.py` y está cubierta por `tests/test_features.py`.

## Datos y partición

- **Limpieza (fase 1):** sin duplicados exactos, sin precios ≤ 0, y tiendas consolidadas `{0: 57, 1: 58, 11: 10}`.
- **Grid:** pares observados + pares de test, desde el mes de lanzamiento de cada producto, con 0 en meses sin venta. Son 12,517,439 filas (27 % del producto cartesiano completo), y la suma neta de ventas coincide exactamente con la fase 1.
- **Objetivo:** `item_cnt_month` recortado a [0, 20].
- **Split secuencial:**
  - Train: meses 0–26. El modelo se ajusta con las filas de 12–26 (5.82 M); los meses 0–11 se usan solo como histórico de lags, porque en ellos el lag 12 no existe.
  - Validación: meses 27–33 (3.35 M filas).
  - Test: mes 34 (214,200 pares).

## Lags y variables finales

| Grupo | Variables | Tratamiento |
|---|---|---|
| Lags del par | `item_cnt_lag_1`, `_2`, `_3`, `_6`, `_12` | 0 si no hubo ventas → `log1p` → `StandardScaler` |
| Medias móviles | `item_cnt_roll_mean_3`, `_6` (ventana que termina en *m − 1*) | `log1p` → `StandardScaler` |
| Contexto del mes anterior | `item_total_lag_1`, `shop_total_lag_1`, `shop_category_total_lag_1`, `item_price_lag_1` | mediana + indicador de faltante → winsorización p1–p99 → `log1p` → `StandardScaler` |
| Antigüedad / calendario | `pair_months_since_first_sale`, `item_months_since_first_sale`, `days_in_month` | mediana → `StandardScaler` |
| Exógenas | `shop_id`, `item_id`, `item_category_id`, `city` (de `shop_name`) | constante (−1 / `"missing"`) → `OrdinalEncoder` → `StandardScaler` |
| Mes del año | `month` | `OneHotEncoder` |

**Principales decisiones** (evidencia en el notebook 02):

- **Lags 1, 2, 3, 6 y 12.** Su correlación con el objetivo va de 0.59 (lag 1) a 0.18 (lag 12), coherente con la ACF/PACF de la fase 1. Usar los lags 1–12 mejora el RMSE solo en 0.0013.
- **`OrdinalEncoder` frente a `TargetEncoder`.** El ordinal gana con HistGB (0.572 frente a 0.617) y con Ridge (0.665 frente a 0.770): la media histórica por producto queda desactualizada en un problema temporal.
- **Imputación por mediana con indicador.** KNN es más preciso (MAE en log de 0.18 frente a 0.76), pero inviable con ~2 M de faltantes, y el NaN del precio es informativo: significa "sin ventas el mes anterior".
- **`log1p` frente a Yeo-Johnson.** Logran una asimetría similar, y `log1p` no tiene parámetros que ajustar. **`StandardScaler` frente a `RobustScaler`**: este último no escala los lags porque su IQR es 0.

## Los 15 modelos (RMSE en validación, meses 27–33)

| # | Modelo | Configuración | RMSE_train* | RMSE_valid |
|---|---|---|---|---|
| 1 | **LightGBM #3** | 255 hojas, lr 0.05, 400 árboles, hojas mín. 100, submuestreo 0.8 | 0.6129 | **0.5644** |
| 2 | RandomForest #3 | 60 árboles, prof. 22, hojas mín. 20, `max_samples` 0.1 | 0.7409 | 0.5664 |
| 3 | LightGBM #2 | 63 hojas, lr 0.05, 600 árboles, submuestreo 0.8 | 0.6474 | 0.5666 |
| 4 | LightGBM #1 | 31 hojas, lr 0.10, 300 árboles | 0.6795 | 0.5667 |
| 5 | HistGradientBoosting #1 | lr 0.10, 200 iteraciones, 31 hojas | 0.6979 | 0.5675 |
| 6 | RandomForest #2 | prof. 16, hojas mín. 50 | 0.7659 | 0.5699 |
| 7 | HistGradientBoosting #2 | lr 0.05, 400 iteraciones, 63 hojas | 0.6601 | 0.5704 |
| 8 | ExtraTrees #3 | prof. 24, hojas mín. 20 | 0.7634 | 0.5719 |
| 9 | HistGradientBoosting #3 | lr 0.10, 300 iteraciones, 127 hojas, L2 = 1 | 0.6022 | 0.5723 |
| 10 | RandomForest #1 | prof. 10, hojas mín. 200 | 0.7959 | 0.5782 |
| 11 | ExtraTrees #2 | prof. 18, hojas mín. 50 | 0.7842 | 0.5783 |
| 12 | ExtraTrees #1 | prof. 12, hojas mín. 200 | 0.8108 | 0.5877 |
| 13 | Ridge #1 | `alpha` = 1 | 0.9361 | 0.6612 |
| 14 | Ridge #2 | `alpha` = 100 | 0.9361 | 0.6612 |
| 15 | Ridge #3 | `alpha` = 10,000 | 0.9362 | 0.6613 |
| — | Referencia | predecir el mes anterior (lag 1) | — | 0.7328 |
| — | Referencia | predecir 0 | — | 0.7744 |

\* El RMSE de train se mide sobre una muestra fija de 1 M filas de train. Es mayor que el de validación porque el objetivo de train tiene el doble de media y más ventas altas; no indica falta de ajuste.

## Modelo ganador

**LightGBM #3**, con **RMSE de validación 0.5644** y RMSE de train 0.6129. Mejora un 23 % frente a repetir el mes anterior.

- **Por qué gana:** tiene la mayor capacidad útil (255 hojas), regularizada con al menos 100 observaciones por hoja y submuestreo de filas y columnas, sin el sobreajuste que mostró HistGradientBoosting al crecer. Además es de los más rápidos (< 2 min).
- **Margen pequeño:** los 5 primeros modelos están dentro de 0.003 de RMSE.

**¿Reentrenar con train + validación?** Se hizo un backtest del procedimiento: el ganador reentrenado con los meses 12–32 empeoró en el mes 33 (RMSE de 0.6222 frente a 0.6012 del modelo 12–26). Por eso `full_pipeline.pkl` usa el modelo ajustado con los meses 12–26. La evidencia proviene de un solo mes, y un backtest con varios orígenes queda como pendiente.

## Fuga evitada

- Todas las variables del mes *m* se calculan solo con meses *< m*: `LagFeatureBuilder` busca la llave (*m − k*, tienda, producto) con *k ≥ 1*.
- Los lags del transformador se verificaron contra `groupby().shift()` en 300 mil filas, y un test confirma que alterar meses futuros no cambia las variables actuales.
- Los lags se calculan antes de cualquier estadístico que dependa de los datos. Medianas, percentiles, categorías, medias y desviaciones se ajustan solo en train.
- El split es estrictamente secuencial (se verifica con una aserción). Test no participa en ninguna decisión, ni siquiera en la de reentrenar.
- En inferencia, el lag 1 del mes 34 coincide exactamente con las ventas reales del mes 33.

## Submission

`outputs/submission.csv`:
- 214,200 filas con `ID, item_cnt_month`, en el orden de `test.csv`.
- Recortado a [0, 20], sin NaN ni infinitos.
- Media de predicción por segmento: pares con historial 0.31, pares nuevos de productos conocidos 0.08, productos nuevos 1.14 (probablemente sobreestimada).

## Pasos siguientes

1. Enviar el submission a Kaggle (celda comentada en el notebook 05) para conocer el RMSE de test.
2. Backtest de reentrenamiento con varios meses y reajuste de `n_estimators`.
3. Mejorar el *cold start*: el 31.7 % de las filas de test tiene productos que el encoder no conoce. Opciones: variables de lanzamientos previos por categoría, o definir el lanzamiento con fechas de catálogo en lugar de la primera venta.
4. Variables adicionales: tendencia del precio, diferencias entre lags, y medias por categoría-ciudad.
