"""Tabla supervisada day-ahead: una fila por (día objetivo d, media hora k).

Origen de predicción: fin del día d-1 (último intervalo observado 23:30-24:00 de d-1).
- Rezagos y estadísticos del target usan exclusivamente días <= d-1.
- Calendario y feriados del día d son conocidos ex-ante.
- El programa diario oficial del COES para el día d se trata como disponible ex-ante
  (supuesto: no se reconstruyen versiones de publicación).
Aplicar la función a toda la historia no expone observaciones del día d ni posteriores:
lo verifica `tests/test_sein_forecast.py::test_features_no_cambian_si_se_altera_el_futuro`.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .calendario import calendar_frame
from .data import SLOTS

LAG_DAYS = (1, 2, 7, 14)
OFFICIAL_FEATURES = ["oficial", "oficial_dia_media", "oficial_r", "oficial_menos_lag7"]


def _shift_rows(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def day_ahead_table(Y: pd.DataFrame, P: pd.DataFrame | None = None) -> pd.DataFrame:
    """Y y P: matrices días x 48 (target ejecutado y programa diario oficial)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # primeros días sin historia -> NaN esperados
        return _day_ahead_table(Y, P)


def _day_ahead_table(Y: pd.DataFrame, P: pd.DataFrame | None = None) -> pd.DataFrame:
    days = Y.index
    y = Y.to_numpy(dtype=float)
    n = len(days)
    feats: dict[str, np.ndarray] = {}
    for lag in LAG_DAYS:
        feats[f"lag{lag}"] = _shift_rows(y, lag)
    week = np.stack([_shift_rows(y, j) for j in range(1, 8)])            # 7 x n x 48, días d-1..d-7
    feats["media7_slot"] = np.nanmean(week, axis=0)
    feats["std7_slot"] = np.nanstd(week, axis=0)
    week_level = np.nanmean(week, axis=(0, 2))                           # nivel medio de la última semana
    feats["nivel_semana"] = np.repeat(week_level[:, None], SLOTS, axis=1)
    prev = _shift_rows(y, 1)
    feats["dia_previo_media"] = np.repeat(np.nanmean(prev, axis=1)[:, None], SLOTS, axis=1)
    feats["dia_previo_max"] = np.repeat(np.nanmax(prev, axis=1)[:, None], SLOTS, axis=1)
    feats["ultimo_valor"] = np.repeat(prev[:, -1][:, None], SLOTS, axis=1)
    for name in ("lag1", "lag7", "media7_slot"):
        feats[f"{name}_r"] = feats[name] / feats["nivel_semana"]
    if P is not None:
        p = P.reindex(days).to_numpy(dtype=float)
        feats["oficial"] = p
        feats["oficial_dia_media"] = np.repeat(np.nanmean(p, axis=1)[:, None], SLOTS, axis=1)
        feats["oficial_r"] = p / feats["nivel_semana"]
        feats["oficial_menos_lag7"] = p - feats["lag7"]

    cal = calendar_frame(days)
    cal_prev = calendar_frame(days - pd.Timedelta(days=1))
    cal_lag7 = calendar_frame(days - pd.Timedelta(days=7))
    for col in ["dow", "mes", "doy_sin", "doy_cos", "feriado", "especial", "vispera_feriado", "post_feriado"]:
        feats[f"obj_{col}"] = np.repeat(cal[col].to_numpy(dtype=float)[:, None], SLOTS, axis=1)
    feats["lag1_era_feriado"] = np.repeat(cal_prev["feriado"].to_numpy(dtype=float)[:, None], SLOTS, axis=1)
    feats["lag7_era_feriado"] = np.repeat(cal_lag7["feriado"].to_numpy(dtype=float)[:, None], SLOTS, axis=1)
    slot = np.tile(np.arange(SLOTS, dtype=float), (n, 1))
    feats["slot"] = slot
    feats["slot_sin"] = np.sin(2 * np.pi * slot / SLOTS)
    feats["slot_cos"] = np.cos(2 * np.pi * slot / SLOTS)

    tab = pd.DataFrame({k: v.reshape(-1) for k, v in feats.items()})
    tab.insert(0, "slot_id", np.tile(np.arange(SLOTS), n))
    tab.insert(0, "dia", np.repeat(days.to_numpy(), SLOTS))
    tab["y"] = y.reshape(-1)
    tab["tipo_dia"] = np.repeat(cal["tipo_dia"].to_numpy(), SLOTS)
    return tab


def feature_columns(tab: pd.DataFrame, with_official: bool = True) -> list[str]:
    drop = {"dia", "slot_id", "y", "tipo_dia"}
    cols = [c for c in tab.columns if c not in drop]
    if not with_official:
        cols = [c for c in cols if c not in OFFICIAL_FEATURES]
    return cols


FEATURE_CONTRACT = {
    "conocidas_ex_ante": ["calendario del día objetivo (día de semana, mes, día del año)", "feriados nacionales, vísperas y post-feriados",
                          "días especiales 24 y 31 de diciembre", "programa diario oficial COES del día objetivo (supuesto ex-ante)"],
    "observadas_hasta_el_origen": ["rezagos 1, 2, 7 y 14 días de la misma media hora", "media y desviación de los últimos 7 días por media hora",
                                   "nivel medio de la última semana", "media, máximo y último valor del día previo"],
    "excluidas": ["demanda ejecutada del día objetivo (target)", "programa semanal (otro horizonte: solo referencia)",
                  "cualquier estadístico centrado o que incluya el día objetivo"],
}
