"""Feriados nacionales del Perú 2022-2027 y atributos de calendario conocidos ex-ante.

Fuentes: D. Leg. 713 y leyes que incorporan feriados (7 de junio desde 2024; 23 de julio desde 2023;
6 de agosto y 9 de diciembre desde 2022). Jueves y Viernes Santo según calendario litúrgico.
No se incluyen días no laborables del sector público: su efecto queda como limitación documentada.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_FIJOS = [  # (mes, día, nombre, año_desde)
    (1, 1, "Año Nuevo", 2000),
    (5, 1, "Día del Trabajo", 2000),
    (6, 7, "Batalla de Arica y Día de la Bandera", 2024),
    (6, 29, "San Pedro y San Pablo", 2000),
    (7, 23, "Día de la Fuerza Aérea del Perú", 2023),
    (7, 28, "Fiestas Patrias", 2000),
    (7, 29, "Fiestas Patrias", 2000),
    (8, 6, "Batalla de Junín", 2022),
    (8, 30, "Santa Rosa de Lima", 2000),
    (10, 8, "Combate de Angamos", 2000),
    (11, 1, "Día de Todos los Santos", 2000),
    (12, 8, "Inmaculada Concepción", 2000),
    (12, 9, "Batalla de Ayacucho", 2022),
    (12, 25, "Navidad", 2000),
]
_SEMANA_SANTA = {  # jueves santo
    2022: "2022-04-14", 2023: "2023-04-06", 2024: "2024-03-28",
    2025: "2025-04-17", 2026: "2026-04-02", 2027: "2027-03-25",
}
_ESPECIALES = [(12, 24, "Nochebuena"), (12, 31, "Fin de año")]  # días laborables con demanda atípica


def feriados(years=range(2022, 2028)) -> pd.DataFrame:
    rows = []
    for y in years:
        for m, d, name, desde in _FIJOS:
            if y >= desde:
                rows.append((pd.Timestamp(y, m, d), name))
        if y in _SEMANA_SANTA:
            j = pd.Timestamp(_SEMANA_SANTA[y])
            rows += [(j, "Jueves Santo"), (j + pd.Timedelta(days=1), "Viernes Santo")]
    out = pd.DataFrame(rows, columns=["fecha", "feriado"]).sort_values("fecha").reset_index(drop=True)
    return out


def especiales(years=range(2022, 2028)) -> pd.DataFrame:
    rows = [(pd.Timestamp(y, m, d), n) for y in years for m, d, n in _ESPECIALES]
    return pd.DataFrame(rows, columns=["fecha", "especial"])


def calendar_frame(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Atributos por día, todos conocidos antes del día pronosticado."""
    fer = set(feriados()["fecha"])
    esp = set(especiales()["fecha"])
    d = pd.DatetimeIndex(days)
    cal = pd.DataFrame(index=d)
    cal["dow"] = d.dayofweek
    cal["mes"] = d.month
    doy = d.dayofyear.to_numpy()
    cal["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    cal["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    cal["feriado"] = [int(x in fer) for x in d]
    cal["especial"] = [int(x in esp) for x in d]
    cal["vispera_feriado"] = [int((x + pd.Timedelta(days=1)) in fer) for x in d]
    cal["post_feriado"] = [int((x - pd.Timedelta(days=1)) in fer) for x in d]
    cal["tipo_dia"] = np.select(
        [cal["feriado"] == 1, cal["dow"] == 6, cal["dow"] == 5], ["feriado", "domingo", "sábado"], "laborable"
    )
    return cal
