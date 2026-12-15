"""Pronóstico day-ahead de la demanda del SEIN (COES) a resolución de 30 minutos.

El notebook orquesta y explica; este paquete contiene las funciones auditables:
- data: carga, alineación temporal y auditoría.
- calendario: feriados nacionales del Perú y atributos de calendario conocidos ex-ante.
- features: tabla supervisada day-ahead sin información posterior al origen.
- models: baselines, SARIMAX por media hora y LightGBM (puntual y cuantílico).
- metrics: métricas puntuales, probabilísticas y prueba Diebold-Mariano.
- monitoring: PSI y escenario de drift.
- results: persistencia del run (métricas, entorno, hashes).
"""
__all__ = ["data", "calendario", "features", "models", "metrics", "monitoring", "results"]
