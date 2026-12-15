"""Métricas puntuales, probabilísticas y comparación Diebold-Mariano.

Convención de residuo (igual que en el curso): residuo = real - predicción.
Residuo medio positivo = subestimación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def seasonal_scale(y_train: np.ndarray, season: int) -> float:
    """Escala MASE: MAE del seasonal naive in-sample en train, solo con pares observados."""
    y = np.asarray(y_train, dtype=float)
    d = np.abs(y[season:] - y[:-season])
    d = d[np.isfinite(d)]
    if len(d) == 0:
        raise ValueError("No hay pares estacionales observados para la escala MASE")
    return float(d.mean())


def point_metrics(y, p, scale: float) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MASE": float(np.mean(np.abs(e)) / scale),
        "WAPE_%": float(100 * np.sum(np.abs(e)) / np.sum(np.abs(y))),
        "Sesgo_MW": float(np.mean(e)),
    }


def pinball(y, q, tau: float) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def ordered_quantiles(qmat: np.ndarray) -> np.ndarray:
    """Ordena por fila los cuantiles (columnas = niveles crecientes). Evita cruces; no recalibra."""
    return np.sort(np.asarray(qmat, float), axis=1)


def probabilistic_metrics(y, qmat: np.ndarray, levels=QUANTILES) -> dict:
    y = np.asarray(y, float)
    q = ordered_quantiles(qmat)
    pins = {f"pinball_{int(t*100)}": pinball(y, q[:, i], t) for i, t in enumerate(levels)}
    lo, hi = q[:, levels.index(0.1)], q[:, levels.index(0.9)]
    return {
        **pins,
        "CRPS_proxy": float(2 * np.mean(list(pins.values()))),
        "cobertura_80": float(np.mean((y >= lo) & (y <= hi))),
        "ancho_80_MW": float(np.mean(hi - lo)),
    }


def interval_metrics(y, lo, hi) -> dict:
    y = np.asarray(y, float)
    return {"cobertura_80": float(np.mean((y >= lo) & (y <= hi))), "ancho_80_MW": float(np.mean(np.asarray(hi) - np.asarray(lo)))}


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, max_lag: int = 7) -> dict:
    """DM sobre pérdidas diarias (p. ej. MAE diario). d = loss_a - loss_b; d<0 favorece a A.

    Varianza de largo plazo con Newey-West (Bartlett) para dependencia serial entre días.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = len(d)
    dm = d - d.mean()
    gamma0 = np.dot(dm, dm) / n
    lrv = gamma0
    for lag in range(1, max_lag + 1):
        w = 1 - lag / (max_lag + 1)
        lrv += 2 * w * np.dot(dm[lag:], dm[:-lag]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return {"n_dias": n, "diferencia_media": float(d.mean()), "DM": float(stat), "p_valor": float(p), "lag_NW": max_lag}


def summarize_by(frame: pd.DataFrame, by: str, pred_cols: list[str], scale: float) -> pd.DataFrame:
    rows = []
    for key, g in frame.groupby(by):
        for c in pred_cols:
            m = point_metrics(g["y"], g[c], scale)
            rows.append({by: key, "modelo": c, **m})
    return pd.DataFrame(rows)
