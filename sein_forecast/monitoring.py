"""Monitoreo: PSI y escenario de drift simulado. Umbrales candidatos, no calibrados."""
from __future__ import annotations

import numpy as np

RULES = {
    "MAE_incremento_max": 0.25,     # alerta si el MAE móvil supera en >25% al de referencia
    "cobertura_80_rango": (0.75, 0.85),
    "PSI_max": 0.25,
}


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index con bordes por cuantiles de la referencia y extremos infinitos."""
    e = np.asarray(expected, float); a = np.asarray(actual, float)
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, eps, None), np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def evaluate_rules(mae_ref: float, mae_now: float, coverage: float, psi_value: float) -> dict:
    lo, hi = RULES["cobertura_80_rango"]
    inc = mae_now / mae_ref - 1
    return {
        "MAE_incremento": float(inc),
        "alerta_MAE": bool(inc > RULES["MAE_incremento_max"]),
        "cobertura_80": float(coverage),
        "alerta_cobertura": bool(not (lo <= coverage <= hi)),
        "PSI": float(psi_value),
        "alerta_PSI": bool(psi_value > RULES["PSI_max"]),
    }
