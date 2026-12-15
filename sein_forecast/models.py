"""Candidatos por nivel de complejidad.

Nivel 0  SeasonalNaive7 (misma media hora 7 días antes) y Naive día previo.
Nivel 1  SARIMAX por media hora: 48 series diarias, SARIMA(1,0,1)(0,1,1)7 + regresores de feriado.
Nivel 2  LightGBM global day-ahead (puntual y cuantílico), con y sin programa oficial (ablación).
Referencia: programa diario oficial del COES (no se entrena).
"""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .calendario import calendar_frame
from .data import SLOTS
from .metrics import QUANTILES, ordered_quantiles

SEED = 42
SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL = (0, 1, 1, 7)
SARIMAX_EXOG = ["feriado", "especial", "vispera_feriado", "post_feriado"]


# ----------------------------------------------------------------------------- nivel 1
def sarimax_by_slot(Y: pd.DataFrame, fit_end: pd.Timestamp, pred_start: pd.Timestamp, pred_end: pd.Timestamp,
                    alpha: float = 0.2) -> dict:
    """Ajusta parámetros con días <= fit_end y produce pronósticos one-step (día siguiente) en [pred_start, pred_end].

    Tras el ajuste, `apply` filtra la serie completa con parámetros congelados: el pronóstico del día d usa
    observaciones hasta d-1 y los regresores de calendario del día d. No se re-estiman parámetros con test.
    """
    exog = calendar_frame(Y.index)[SARIMAX_EXOG].astype(float)
    full = Y.loc[:pred_end]
    ex_full = exog.loc[:pred_end]
    mean = pd.DataFrame(index=full.loc[pred_start:].index, columns=range(SLOTS), dtype=float)
    lo, hi = mean.copy(), mean.copy()
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(SLOTS):
            y_fit = full.loc[:fit_end, k].to_numpy()
            res = SARIMAX(y_fit, exog=ex_full.loc[:fit_end].to_numpy(), order=SARIMAX_ORDER,
                          seasonal_order=SARIMAX_SEASONAL).fit(disp=False)
            res_full = res.apply(full[k].to_numpy(), exog=ex_full.to_numpy())
            i0 = full.index.get_loc(pred_start)
            pr = res_full.get_prediction(start=i0, end=len(full) - 1)
            ci = pr.conf_int(alpha=alpha)
            mean[k] = pr.predicted_mean
            lo[k], hi[k] = ci[:, 0], ci[:, 1]
    return {"mean": mean, "lo": lo, "hi": hi, "seconds": time.time() - t0}


# ----------------------------------------------------------------------------- nivel 2
def lgb_params(objective="regression", alpha=None, num_leaves=31, n_estimators=600, learning_rate=0.05, **_):
    p = dict(objective=objective, n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
             min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             random_state=SEED, n_jobs=-1, verbosity=-1)
    if alpha is not None:
        p["alpha"] = alpha
    return p


def _target(rows: pd.DataFrame, mode: str):
    if mode == "ratio":   # y / nivel medio de la última semana: permite a los árboles seguir el crecimiento
        return rows["y"] / rows["nivel_semana"], rows["nivel_semana"].to_numpy()
    return rows["y"], np.ones(len(rows))


def month_starts(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS"))


def walk_forward_lgb(tab: pd.DataFrame, feats: list[str], months: list[pd.Timestamp], target: str = "nivel",
                     quantiles: tuple | None = None, **hp) -> tuple[pd.DataFrame, dict]:
    """Walk-forward con ventana expansiva y re-entrenamiento mensual.

    Para cada mes m: entrena con días < m (filas sin nulos) y pronostica los días del mes m.
    Dentro del mes, las features se actualizan con días observados (origen = fin del día previo).
    """
    preds, timings, models = [], 0.0, None
    for m in months:
        nxt = m + pd.offsets.MonthBegin(1)
        tr = tab[(tab["dia"] < m)].dropna(subset=feats + ["y"])
        te = tab[(tab["dia"] >= m) & (tab["dia"] < nxt)].copy()
        if te.empty:
            continue
        ytr, _ = _target(tr, target)
        _, scale = _target(te, target)
        t0 = time.time()
        if quantiles is None:
            models = lgb.LGBMRegressor(**lgb_params(**hp)).fit(tr[feats], ytr)
            te["pred"] = models.predict(te[feats]) * scale
        else:
            qs = []
            for q in quantiles:
                mdl = lgb.LGBMRegressor(**lgb_params(objective="quantile", alpha=q, **hp)).fit(tr[feats], ytr)
                qs.append(mdl.predict(te[feats]) * scale)
            qs = ordered_quantiles(np.column_stack(qs))
            for i, q in enumerate(quantiles):
                te[f"q{int(q*100)}"] = qs[:, i]
        timings += time.time() - t0
        preds.append(te)
    out = pd.concat(preds, ignore_index=True)
    return out, {"seconds_fit_predict": timings, "last_model": models}


def conformal_adjust(y_val, lo_val, hi_val, level: float = 0.8) -> float:
    """CQR (Romano et al., 2019): margen ajustado SOLO en validación para la banda P10-P90."""
    y_val, lo_val, hi_val = map(lambda a: np.asarray(a, float), (y_val, lo_val, hi_val))
    scores = np.maximum(lo_val - y_val, y_val - hi_val)
    n = len(scores)
    qlev = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, qlev))


def empirical_sn_quantiles(tab_train: pd.DataFrame, tab_eval: pd.DataFrame, quantiles=QUANTILES) -> np.ndarray:
    """Baseline probabilístico: SeasonalNaive7 + cuantiles empíricos de (y - lag7) en train, por media hora."""
    r = (tab_train["y"] - tab_train["lag7"]).groupby(tab_train["slot_id"]).quantile(list(quantiles)).unstack()
    off = r.reindex(tab_eval["slot_id"]).to_numpy()
    return ordered_quantiles(tab_eval["lag7"].to_numpy()[:, None] + off)
