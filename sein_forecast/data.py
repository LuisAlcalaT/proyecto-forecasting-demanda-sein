"""Carga, alineación temporal y auditoría de la demanda del SEIN publicada por el COES."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "DemandaCOES.xlsx"
SLOTS = 48  # intervalos de 30 minutos por día
COLUMNS = ["ejecutado", "prog_diaria", "prog_semanal"]


def load_coes(path: Path = DATA_PATH) -> pd.DataFrame:
    """Lee el Excel exportado del portal COES y devuelve una serie regular de 30 minutos.

    El COES rotula cada registro con la hora de FIN del intervalo (00:30 ... 00:00 del día siguiente).
    Se resta 30 minutos para indexar por INICIO de intervalo; así cada día calendario contiene
    exactamente los intervalos 00:00 ... 23:30 y no se mezclan días al construir features.
    """
    raw = pd.read_excel(path, header=3)
    raw.columns = ["fecha"] + COLUMNS
    raw["fecha"] = pd.to_datetime(raw["fecha"], format="%d/%m/%Y %H:%M", errors="coerce")
    for col in COLUMNS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["fecha"])
    raw["inicio"] = raw["fecha"] - pd.Timedelta(minutes=30)
    out = raw.set_index("inicio").sort_index()[COLUMNS]
    out.index.name = "inicio"
    return out


def audit(df: pd.DataFrame) -> dict:
    """Auditoría de calidad: tamaño, rango, gaps, duplicados, nulos y estadísticos del target."""
    expected = pd.date_range(df.index.min(), df.index.max(), freq="30min")
    y = df["ejecutado"]
    return {
        "filas": int(len(df)),
        "columnas": int(df.shape[1]),
        "inicio": str(df.index.min()),
        "fin": str(df.index.max()),
        "frecuencia_modal": str(pd.Series(df.index).diff().mode().iloc[0]),
        "intervalos_faltantes": int(len(expected.difference(df.index))),
        "duplicados": int(df.index.duplicated().sum()),
        "nulos": {c: int(df[c].isna().sum()) for c in df.columns},
        "dias_completos": int((df.groupby(df.index.normalize()).size() == SLOTS).sum()),
        "target_media_MW": float(y.mean()),
        "target_std_MW": float(y.std()),
        "target_min_MW": float(y.min()),
        "target_max_MW": float(y.max()),
        "target_cv": float(y.std() / y.mean()),
        "momento_min": str(y.idxmin()),
        "momento_max": str(y.idxmax()),
    }


def to_daily_matrix(series: pd.Series) -> pd.DataFrame:
    """Matriz días x 48: columna k = intervalo que inicia a las k*30 minutos. Solo días completos."""
    frame = pd.DataFrame({
        "dia": series.index.normalize(),
        "slot": series.index.hour * 2 + series.index.minute // 30,
        "valor": series.to_numpy(),
    })
    mat = frame.pivot(index="dia", columns="slot", values="valor")
    mat = mat[mat.notna().sum(axis=1) == SLOTS]
    mat.index = pd.DatetimeIndex(mat.index, freq="D", name="dia")
    mat.columns.name = "slot"
    return mat


def robust_outliers(series: pd.Series, season: int = 7 * SLOTS, k: float = 5.0) -> pd.DataFrame:
    """Candidatos a outlier por MAD sobre la diferencia estacional semanal (no certifica errores de medición)."""
    diff = series - series.shift(season)
    med = diff.median()
    mad = (diff - med).abs().median()
    z = 0.6745 * (diff - med) / mad
    flags = z.abs() > k
    return pd.DataFrame({"valor": series[flags], "dif_semanal": diff[flags], "z_robusto": z[flags]})


def slot_label(k: int) -> str:
    return f"{k // 2:02d}:{'30' if k % 2 else '00'}"


def daily_energy_gwh(series: pd.Series) -> pd.Series:
    """Energía diaria en GWh: suma de potencia media (MW) x 0,5 h / 1000."""
    return series.groupby(series.index.normalize()).sum() * 0.5 / 1000.0


def peak_hours_mask(index: pd.DatetimeIndex, start: int = 18, end: int = 23) -> np.ndarray:
    """Horas punta del SEIN (18:00-23:00) usadas solo para segmentar el error."""
    return (index.hour >= start) & (index.hour < end)
