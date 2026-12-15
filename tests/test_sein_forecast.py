"""Contratos sintéticos: no requieren el Excel del COES ni entrenan los modelos reales."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sein_forecast import calendario as CAL, features as FE, metrics as MT, monitoring as MON, models as M  # noqa: E402
from sein_forecast.data import SLOTS, to_daily_matrix  # noqa: E402


def synthetic(days=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * SLOTS, freq="30min")
    base = 7000 + 600 * np.sin(2 * np.pi * (idx.hour + idx.minute / 60 - 6) / 24) - 300 * (idx.dayofweek == 6)
    y = pd.Series(base + rng.normal(0, 40, len(idx)), index=idx)
    p = y + rng.normal(0, 60, len(idx))
    return to_daily_matrix(y), to_daily_matrix(p)


def test_matriz_diaria_tiene_48_slots():
    Y, _ = synthetic(10)
    assert Y.shape == (10, SLOTS)


def test_features_no_cambian_si_se_altera_el_futuro():
    """Invariante anti-leakage: alterar la demanda desde el día d no cambia las features de días <= d."""
    Y, P = synthetic(60)
    cut = Y.index[40]
    tab = FE.day_ahead_table(Y, P)
    Y2 = Y.copy()
    Y2.loc[cut:] = Y2.loc[cut:] * 5 + 1234
    tab2 = FE.day_ahead_table(Y2, P)
    cols = FE.feature_columns(tab, with_official=True)
    a = tab.loc[tab.dia <= cut, cols].fillna(-1).to_numpy()
    b = tab2.loc[tab2.dia <= cut, cols].fillna(-1).to_numpy()
    assert np.allclose(a, b)
    # y sí cambia: el target del día de corte está en la fila, no en las features
    assert not np.allclose(tab.loc[tab.dia == cut, "y"], tab2.loc[tab2.dia == cut, "y"])


def test_seasonal_naive_alineado_a_7_dias():
    Y, P = synthetic(30)
    tab = FE.day_ahead_table(Y, P)
    d, k = Y.index[20], 37
    row = tab[(tab.dia == d) & (tab.slot_id == k)].iloc[0]
    assert row["lag7"] == pytest.approx(Y.loc[d - pd.Timedelta(days=7), k])
    assert row["lag1"] == pytest.approx(Y.loc[d - pd.Timedelta(days=1), k])


def test_ablacion_sin_oficial_excluye_columnas_oficiales():
    Y, P = synthetic(20)
    tab = FE.day_ahead_table(Y, P)
    assert not set(FE.OFFICIAL_FEATURES) & set(FE.feature_columns(tab, with_official=False))


def test_feriados_conocidos():
    f = set(CAL.feriados(range(2023, 2027))["fecha"])
    for d in ["2024-06-07", "2023-07-23", "2025-08-06", "2026-12-09", "2026-04-03", "2025-07-28"]:
        assert pd.Timestamp(d) in f
    assert pd.Timestamp("2023-06-07") not in f  # el 7 de junio rige desde 2024


def test_pinball_y_cobertura():
    y = np.array([0.0, 10.0])
    assert MT.pinball(y, np.array([5.0, 5.0]), 0.5) == pytest.approx(2.5)
    q = np.array([[-1, 0, 1, 2, 3], [20, 19, 18, 17, 16]], float)  # segunda fila cruzada a propósito
    oq = MT.ordered_quantiles(q)
    assert (np.diff(oq, axis=1) >= 0).all()
    m = MT.probabilistic_metrics(y, q)
    assert m["cobertura_80"] == pytest.approx(0.5)
    assert m["CRPS_proxy"] == pytest.approx(2 * np.mean([m[k] for k in m if k.startswith("pinball_")]))


def test_mase_escala_seasonal():
    y = np.tile(np.arange(7.0), 10)          # patrón semanal perfecto: el seasonal naive no comete error
    assert MT.seasonal_scale(y, 7) == pytest.approx(0.0, abs=1e-12)
    y2 = np.arange(20.0)                      # tendencia lineal: diferencia a 7 pasos = 7
    assert MT.seasonal_scale(y2, 7) == pytest.approx(7.0)


def test_psi_cero_para_misma_distribucion():
    x = np.random.default_rng(1).normal(size=5000)
    assert MON.psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert MON.psi(x, x + 3) > 0.25


def test_cqr_margen_cero_si_ya_cubre():
    y = np.zeros(100)
    assert M.conformal_adjust(y, y - 1, y + 1) < 0
