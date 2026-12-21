"""Tests con pytest para datasets.py.

Dataset de entrada: archivos Parquet de prueba generados en ``tmp_path``.
"""

import numpy as np
import pandas as pd
import pytest

from auditor import ErrorDatos
from datasets import BaseTabla, GeneradorDatasets, TablaJuego


def _crear_parquets(carpeta):
    pd.DataFrame({
        "user_pseudo_id": ["u1", "u1", "u2", "u3", "u1", "u3", "u4"],
        "table_date": pd.to_datetime([
            "2026-09-01", "2026-09-05", "2026-09-03", "2026-09-04",
            "2026-09-10", "2026-09-10", "2026-09-02",
        ]),
        "timestamp": pd.to_datetime([
            "2026-09-01 10:00", "2026-09-05 12:00", "2026-09-03 15:00",
            "2026-09-04 09:00", "2026-09-10 11:00", "2026-09-10 14:00", "2026-09-02 09:00",
        ]),
        "user_type": ["free", "Desconocido", "Desconocido", "free", "free", "vip", "free"],
        "user_level": [5, 7, 3, 2, 9, 4, 2],
        "games_played": [10, 12, 4, 2, 15, 6, 3],
        "ads_watched": [4, 6, 0, 1, 8, 2, 1],
        "total_purchases": [0, 0, 1, 0, 0, 1, 0],
        "hearts": [3, 2, 5, 3, 3, 5, 3],
        "dices": [1, 1, 2, 0, 1, 1, 0],
        "watches": [0, 1, 2, 0, 1, 1, 0],
        "days_since_install": [20, 24, 2, 1, 29, 7, 5],
        "played_day": [8, 9, 2, 1, 10, 3, 2],
        "relaxed_mode": ["normal", "relax", "normal", "normal", "normal", "normal", "normal"],
        "game_id": ["sudoku", "tangram", "sudoku", "sudoku", "sudoku", "sudoku", "sudoku"],
        "end_reason": ["win", "quit", "win", "win", "win", "win", "win"],
        "time_to_end": [60.0, 120.0, 90.0, 45.0, 80.0, 50.0, 40.0],
        "is_fav": [1, 0, 0, 0, 1, 0, 0],
        "percentil": [80.0, np.nan, 50.0, -1.0, 85.0, 70.0, 40.0],
        "weekly_goals": [1, 2, 0, 0, 3, 1, 0],
        "session_id": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"],
        "geo_country": ["Spain", "Spain", "Mexico", "Spain", "Spain", "Spain", "Spain"],
        "device_os": ["android", "android", "ios", "android", "android", "android", "android"],
        "device_category": ["mobile", "mobile", "mobile", "tablet", "mobile", "tablet", "mobile"],
        "ua_medium": ["organic", "organic", "paid", "organic", "organic", "organic", "organic"],
    }).to_parquet(carpeta / "minipuzzles_eventos_juego_limpio.parquet", index=False)

    pd.DataFrame({
        "user_pseudo_id": ["u1"],
        "table_date": pd.to_datetime(["2026-09-05"]),
        "user_type": ["free"],
        "challenge_id": ["c1"],
        "end_reason": ["win"],
        "attempt": [1],
        "time_to_complete": [100.0],
        "clocks_used": [1],
    }).to_parquet(carpeta / "minipuzzles_eventos_retos_limpio.parquet", index=False)

    pd.DataFrame({
        "user_pseudo_id": ["u1", "u1"],
        "table_date": pd.to_datetime(["2026-09-01", "2026-09-05"]),
        "ad_type": ["interstitial", "rewarded"],
        "ad_value": [0.01, 0.03],
    }).to_parquet(carpeta / "minipuzzles_eventos_anuncios_limpio.parquet", index=False)

    pd.DataFrame({
        "user_pseudo_id": ["u2", "u3"],
        "table_date": pd.to_datetime(["2026-09-03", "2026-09-10"]),
        "product_type": ["vip", "vip"],
        "offer_type": ["oferta", "normal"],
        "usd_value": [4.99, 4.99],
    }).to_parquet(carpeta / "minipuzzles_eventos_compra_limpio.parquet", index=False)

    pd.DataFrame({
        "user_pseudo_id": ["u1", "u2", "u4"],
        "table_date": pd.to_datetime(["2026-09-05", "2026-09-03", "2026-09-02"]),
        "purchases_to_date": [0, 1, 0],
        "vip_purchases_to_date": [0, 1, 0],
        "ad_revenue_to_date": [0.04, 0.0, 0.01],
        "total_revenue_to_date": [0.04, 4.99, 0.01],
        "purchase_segment": ["Free", "VIP", "Free"],
        "app_remove_data": [pd.NaT, pd.NaT, pd.Timestamp("2026-09-03 12:00")],
        "lifetime_total_purchases": [99, 99, 99],
    }).to_parquet(carpeta / "minipuzzles_historial_compras_limpio.parquet", index=False)


def test_validaciones_basicas(tmp_path):
    with pytest.raises(ErrorDatos):
        TablaJuego(tmp_path / "no_existe.parquet")

    _crear_parquets(tmp_path)
    gen = GeneradorDatasets(tmp_path)
    assert all(isinstance(t, BaseTabla) for t in gen.tablas.values())

    with pytest.raises(ErrorDatos):
        gen.crear_periodo("2026-08-31", "2026-09-06", "2026-09-06", "2026-09-13")


def test_agrupacion_bajas_y_tres_modelos(tmp_path):
    _crear_parquets(tmp_path)
    gen = GeneradorDatasets(tmp_path)

    # En fuga, u4 (desinstalado el 3 sep sin volver a jugar) queda excluido
    df = gen.crear_periodo(
        "2026-08-31", "2026-09-06", "2026-09-07", "2026-09-13", "train_1", quitar_desinstalados=True
    ).set_index("user_pseudo_id")

    assert sorted(df.index.tolist()) == ["u1", "u2", "u3"]
    assert "lifetime_total_purchases" not in df.columns
    assert "app_remove_data" not in df.columns
    assert "_fecha_baja" not in df.columns
    assert df.loc["u1", "segmento_cliente"] == "Free"
    assert df.loc["u1", "fuga"] == 0
    assert df.loc["u2", "segmento_cliente"] == "VIP"
    assert np.isnan(df.loc["u2", "tasa_victoria_retos"])
    assert df.loc["u2", "fuga"] == 1

    # En clustering se conservan todos los usuarios del mes (incluido u4)
    clust = gen.generar_clustering(tmp_path, guardar=False)
    assert len(clust) == 4 and "fuga" not in clust.columns

    # En VIP solo entran los Free activos (u1 y u3); u3 pasa a VIP el 10 sep
    vip = gen.generar_vip(tmp_path, guardar=False)["train"]
    vip_s1 = vip[vip["semana"] == "train_1"].set_index("user_pseudo_id")
    assert sorted(vip_s1.index.tolist()) == ["u1", "u3"]
    assert vip_s1.loc["u1", "pasa_a_vip"] == 0
    assert vip_s1.loc["u3", "pasa_a_vip"] == 1
