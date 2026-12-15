# Model Card — Pronóstico del consumo de electricidad en el Perú (SEIN)

**Autor:** Luis Angel Toledo Alcala · **Curso:** Forecasting for Data Science (UNI) · **Run:** `results/runs/sein_demanda-20261215T014136Z`

## 1. Uso previsto

| Campo | Detalle |
|---|---|
| Decisión que apoya | Programa de despacho del día siguiente y dimensionamiento de reserva del SEIN |
| Usuario | Analista de programación de la operación |
| Salida | Demanda (MW) para las 48 medias horas del día siguiente: P10, P25, P50, P75, P90 y pronóstico puntual |
| Origen / horizonte | Fin del día d-1 / día d completo (estrategia directa, sin recursión) |
| Uso no recomendado | Pronóstico de la máxima demanda en punta con el P50 (ver §5) |

## 2. Datos

- **Fuente:** COES, Portal de información, Demanda del SEIN (exportación manual, `data/DemandaCOES.xlsx`, SHA-256 `37a340e8…`).
- **Periodo:** 01/01/2023–30/11/2026, 30 minutos, 68.640 registros, 1.430 días completos. Sin nulos, duplicados ni gaps.
- **Columnas:** EJECUTADO (target, MW), PROG. DIARIA (programa oficial del día), PROG. SEMANAL (solo referencia).
- **Transformación:** el COES rotula por fin de intervalo; se reindexa por inicio para que cada día tenga 48 intervalos.

## 3. Información admitida (contrato anti-leakage)

| Clase | Variables |
|---|---|
| Conocidas ex-ante | Calendario del día objetivo, feriados nacionales del Perú, vísperas, post-feriados, 24 y 31 de diciembre, PROG. DIARIA del día objetivo |
| Observadas hasta el origen | Rezagos 1, 2, 7 y 14 días de la misma media hora; media y desviación de 7 días; nivel de la última semana; media, máximo y último valor del día previo |
| Excluidas | Demanda ejecutada del día objetivo; PROG. SEMANAL como feature; ventanas centradas |

Verificado por `tests/test_sein_forecast.py::test_features_no_cambian_si_se_altera_el_futuro` y por una celda ejecutable del notebook (§2.2).

## 4. Validación y métricas

- **Split cronológico:** train 01/01/2023–30/06/2025 (912 días) · validación 01/07/2025–31/12/2025 (184) · test 01/01/2026–30/11/2026 (334, consultado una vez).
- **Walk-forward:** día a día con ventana expansiva; LightGBM re-entrenado al inicio de cada mes; SARIMAX con parámetros congelados y estado filtrado.
- **Selección:** menor MASE en validación. Elegido: **LightGBM** (`objective=regression`, `n_estimators=600`, `learning_rate=0.05`, `num_leaves=63`, target en MW, semilla 42).
- **Probabilístico:** LightGBM cuantílico (5 niveles, `n_estimators=300`), cuantiles ordenados, banda P10–P90 calibrada con CQR ajustado solo en validación (+43,7 MW).

### Métricas en test (01/01/2026–30/11/2026, 16.032 medias horas)

| Modelo | MAE (MW) | RMSE (MW) | MASE | WAPE (%) | Sesgo (MW) |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **98,5** | **128,0** | **0,586** | **1,32** | +21,5 |
| LightGBM sin programa oficial (ablación) | 106,8 | 139,6 | 0,635 | 1,43 | +28,6 |
| SARIMAX por media hora | 108,2 | 144,1 | 0,643 | 1,45 | +28,2 |
| Programa diario COES (referencia) | 110,8 | 143,7 | 0,659 | 1,48 | −22,8 |
| Programa semanal COES (otro horizonte) | 148,5 | 187,4 | 0,883 | 1,99 | −32,3 |
| SeasonalNaive7 | 175,5 | 260,7 | 1,044 | 2,35 | +16,1 |
| Naive día previo | 275,5 | 423,9 | 1,638 | 3,69 | +2,0 |

Sesgo = media(real − predicción); positivo = subestimación. Escala MASE = MAE del seasonal naive semanal en train (168,2 MW).

| Intervalo P10–P90 (nominal 80 %) | Cobertura | Ancho (MW) | CRPS proxy |
|---|---:|---:|---:|
| LightGBM cuantílico + CQR (validación) | 0,796 | 317,7 | 69,7 |
| LightGBM cuantílico sin calibrar | 0,638 | 230,4 | 71,1 |
| SARIMAX gaussiano | 0,828 | 358,4 | — |
| SeasonalNaive7 + cuantiles empíricos | 0,790 | 502,2 | 129,4 |

**Fecha de referencia — martes 28/07/2026 (feriado de Fiestas Patrias):** MAE del día LightGBM 116,6 MW · programa COES 129,7 MW · SeasonalNaive7 539,7 MW.

## 5. Supuestos y riesgos de uso

1. **Pico diario:** LightGBM subestima la máxima demanda diaria (MAE 129,6 MW; sesgo +93,3 MW) y ahí el programa COES es mejor (106,8 MW).
2. **Programa oficial ex-ante:** se asume disponible antes del día pronosticado, con información hasta las 24:00 de d-1; no se reconstruyen sus versiones de publicación. Su aporte es de 7,8 % en MAE (ablación predictiva, no causal).
3. **Variables no incluidas:** clima y días no laborables del sector público.
4. **Residuos** autocorrelacionados (Ljung–Box p < 0,001), no normales (Jarque–Bera) y heterocedásticos (ARCH LM): los intervalos se validan por cobertura empírica, no por supuesto gaussiano.
5. **Evidencia:** 11 meses de test con una semilla y una rejilla de 4 configuraciones.
6. **Costos:** las cifras en US$ de la presentación son supuestos ilustrativos, no costos reales de desvío.

## 6. Plan de monitoreo y reentrenamiento

| Señal | Umbral | Acción | Responsable |
|---|---|---|---|
| Error | MAE móvil de 4 semanas > 125 % del MAE de validación (92,2 MW) | Revisar eventos atípicos; re-entrenar fuera de calendario | Analista de programación |
| Calibración | Cobertura P10–P90 de 4 semanas fuera de 0,75–0,85 | Recalcular margen CQR con las últimas 8 semanas | Analista de programación |
| Drift de datos | PSI de la demanda > 0,25 frente a la ventana de entrenamiento | Verificar crecimiento estructural o cambios en la red; ampliar ventana | Jefe de programación |
| Calidad | Intervalo faltante, duplicado o programa oficial ausente | Bloquear pronóstico y usar SARIMAX como respaldo | Ingeniería de datos |
| Rutina | Mensual | Re-entrenar LightGBM con ventana expansiva y registrar un nuevo run | Analista de programación |

En el test real: MAE +6,9 % frente a validación (sin alerta), cobertura 0,796 (sin alerta), PSI de la demanda 1,29 (alerta esperada por el crecimiento de la demanda en 2026). En el escenario simulado (+20 % de demanda en sep–nov) se activan las tres alertas.

## 7. Conclusiones y recomendaciones

**Conclusiones**

1. LightGBM reduce el error 11,0 % frente al programa diario del COES y 43,9 % frente al seasonal naive, gana en 9 de 11 meses y la diferencia es significativa (Diebold–Mariano, p = 0,001).
2. La mejora proviene de combinar historia, calendario peruano y programa oficial; ninguna fuente por separado alcanza ese resultado.
3. El rango P10–P90 calibrado en validación cubre 79,6 % en test, cerca del 80 % nominal, con una banda 37 % más angosta que la del método simple.
4. Para la máxima demanda diaria, el programa del COES sigue siendo más preciso.

**Recomendaciones**

1. Usar LightGBM como apoyo a la programación del día siguiente, junto con el programa del COES, publicando P10/P50/P90.
2. Para decisiones de potencia en punta, usar el programa del COES o el P90 del modelo.
3. Re-entrenar mensualmente y aplicar las reglas de monitoreo de la sección 6.
4. Mantener el calendario de feriados y días no laborables como dato maestro actualizado.
5. Validar el modelo con el horario real de elaboración del programa diario y con costos reales de desvío antes de su uso operativo.
