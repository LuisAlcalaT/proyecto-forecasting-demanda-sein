# Pronóstico del consumo de electricidad en el Perú (SEIN)

Proyecto final del curso **Forecasting for Data Science** — Maestría en Data Science, UNI.
Alumno: **Luis Angel Toledo Alcala** · Docente: Prof. Jaime Lincovil

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisAlcalaT/proyecto-forecasting-demanda-sein/blob/main/notebooks/proyecto_final_demanda_sein.ipynb)

## Objetivo

Pronosticar la demanda eléctrica del SEIN para el día siguiente, en cada una de las 48 medias horas, y comparar el resultado con el programa diario oficial del COES.

## Datos

- Fuente: COES, Portal de información → Demanda del SEIN (datos públicos).
- Periodo: 01/01/2023 al 30/11/2026, cada 30 minutos (68 640 registros, sin datos faltantes).
- Columnas: demanda ejecutada (variable a predecir), programa diario y programa semanal del COES.

## Metodología

1. Revisión de los datos: calidad, patrones por hora, día y mes, feriados, estacionariedad.
2. Separación cronológica de los datos:
   - Entrenamiento: 01/01/2023 – 30/06/2025
   - Validación: 01/07/2025 – 31/12/2025 (para elegir el modelo)
   - Test: 01/01/2026 – 30/11/2026 (evaluado una sola vez)
3. Modelos comparados: repetir el día anterior, repetir la semana pasada, SARIMAX y LightGBM. El programa diario del COES se usa como referencia.
4. Validación walk-forward: cada día se pronostica solo con información disponible hasta el día anterior. LightGBM se reentrena cada mes.
5. Pronóstico probabilístico con cuantiles P10, P50 y P90.

## Resultados (test 01/01/2026 – 30/11/2026)

| Modelo | MAE (MW) | MASE | WAPE (%) |
|---|---:|---:|---:|
| **LightGBM** | **98,5** | **0,586** | **1,32** |
| LightGBM sin programa COES | 106,8 | 0,635 | 1,43 |
| SARIMAX | 108,2 | 0,643 | 1,45 |
| Programa diario COES | 110,8 | 0,659 | 1,48 |
| Repetir la semana pasada | 175,5 | 1,044 | 2,35 |

- LightGBM tiene 11,0 % menos error que el programa del COES y gana en 9 de 11 meses (Diebold–Mariano, p = 0,001).
- El rango P10–P90 acierta el 79,6 % de las veces (objetivo: 80 %).
- Ejemplo, martes 28/07/2026 (feriado): error de LightGBM 116,6 MW, COES 129,7 MW y repetir la semana pasada 539,7 MW.

## Estructura del repositorio

```
data/            datos originales del COES
notebooks/       notebook principal ejecutado
sein_forecast/   funciones usadas en el notebook
protocols/       definición del experimento (split, horizonte y variables)
tests/           pruebas (incluye la verificación de que no se usan datos del futuro)
results/         métricas y resultados de la ejecución
figures/         gráficos
docs/            presentación ejecutiva y model card (PDF)
MODEL_CARD.md    ficha del modelo
```

## Cómo ejecutarlo

En Google Colab: botón **Abrir en Colab** y luego *Entorno de ejecución → Ejecutar todas* (8–10 min).

En local:

```bash
pip install -r requirements.txt
python -m pytest -q tests
jupyter lab notebooks/proyecto_final_demanda_sein.ipynb
```

Se usó un asistente de IA como apoyo para el código y la documentación; los resultados fueron revisados por el autor.

## Conclusiones

1. LightGBM con historia de la demanda, calendario peruano y programa oficial reduce el error 11,0 % frente al programa diario del COES y 43,9 % frente a repetir la semana pasada.
2. El rango P10–P90 calibrado en validación acierta el 79,6 % de las veces en test.
3. En la demanda máxima de cada día, el programa del COES sigue siendo más preciso.

## Recomendaciones

1. Usar el modelo como apoyo a la programación del día siguiente, junto con el programa del COES.
2. Para la hora punta, usar el programa del COES o el P90 del modelo.
3. Reentrenar el modelo cada mes y mantener actualizado el calendario de feriados.
