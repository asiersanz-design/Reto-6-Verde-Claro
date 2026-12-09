"""Tests unitarios para auditor.py y limpiador.py.

Dataset de entrada: ficheros CSV temporales generados en ``tmp_path`` de pytest.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from auditor import AuditorDatos, BaseDataset, ErrorDatos
from limpiador import LimpiadorDatos


def test_error_si_archivo_no_existe(tmp_path: Path) -> None:
    """Comprueba que se lanza ErrorDatos si el CSV no existe."""
    with pytest.raises(ErrorDatos):
        AuditorDatos(tmp_path / "no_existe.csv")


def test_auditar_archivo_pequeno_y_missingno(tmp_path: Path) -> None:
    """Comprueba muestra inicial, describe, tabla de nulos con porcentaje y missingno."""
    csv_origen = tmp_path / "mini.csv"
    csv_origen.write_text(
        "id,valor,os,extra_nulos\n"
        "1,10,Android,\n"
        "2,,iOS,\n"
        "1,10,Android,\n"
        "3,1000,iOS,ok\n",
        encoding="utf-8",
    )

    auditor = AuditorDatos(csv_origen)
    resumen = auditor.auditar(n_filas=2, generar_graficos=True)

    assert resumen["total_filas"] == 4
    assert resumen["duplicados_exactos"] == 1
    assert resumen["porcentaje_duplicados"] == 25.0
    assert isinstance(resumen["describe"], pd.DataFrame)
    assert list(resumen["tabla_nulos"].columns) == ["columna", "tipo", "nulos", "porcentaje"]
    assert resumen["tabla_nulos"]["nulos"].tolist() == [3, 1, 0, 0]
    assert resumen["tabla_nulos"]["porcentaje"].tolist() == [75.0, 25.0, 0.0, 0.0]
    assert len(resumen["muestra_inicial"]) == 2
    assert len(resumen["figuras_missingno"]) == 1


def test_auditar_archivo_grande_5_trozos_missingno(tmp_path: Path) -> None:
    """Comprueba que al superar el umbral se generan 5 trozos equidistantes de missingno."""
    csv_origen = tmp_path / "grande.csv"
    lineas = ["id,valor"] + [f"{i},{i * 2}" for i in range(100)]
    csv_origen.write_text("\n".join(lineas) + "\n", encoding="utf-8")

    auditor = AuditorDatos(csv_origen, chunk_size=30, umbral_grande_mb=0.0)
    figuras = auditor.generar_missingno(filas_por_trozo=10)

    assert len(figuras) == 5


def test_validacion_reglas_invalidas(tmp_path: Path) -> None:
    """Comprueba que validar_reglas rechaza secciones no soportadas."""
    csv_origen = tmp_path / "ejemplo.csv"
    csv_origen.write_text("col1,col2\n1,2\n", encoding="utf-8")

    limpiador = LimpiadorDatos(csv_origen)
    with pytest.raises(ErrorDatos):
        limpiador.validar_reglas({"seccion_inventada": True})


def test_limpiar_exporta_csv_y_parquet(tmp_path: Path) -> None:
    """Comprueba el pipeline completo de limpieza por bloques y exportacion dual."""
    csv_origen = tmp_path / "ventas.csv"
    csv_origen.write_text(
        "id,valor,percentil,os\n"
        "1,10,-1, Android \n"
        "1,10,-1, Android \n"
        "2,,50,iOS\n"
        "3,20,80,\n"
        "4,9999,90,iOS\n",
        encoding="utf-8",
    )

    resumen = AuditorDatos(csv_origen, chunk_size=2).auditar(generar_graficos=False, imprimir=False)
    limpiador = LimpiadorDatos(csv_origen, directorio_salida=tmp_path / "out", chunk_size=2)

    salidas = limpiador.limpiar(
        {
            "reemplazar": {"percentil": {-1: None}},
            "texto": {"os": ["strip", "lower"]},
            "duplicados": "eliminar_exactos",
            "outliers": {"valor": "recortar_iqr"},
            "nulos": {"valor": "mediana", "os": {"valor_fijo": "desconocido"}},
        },
        resumen=resumen,
    )

    assert salidas["csv"].exists()
    assert salidas["parquet"].exists()
    df_csv = pd.read_csv(salidas["csv"])
    df_pq = pd.read_parquet(salidas["parquet"])
    assert len(df_csv) == 4
    assert len(df_pq) == 4
    assert df_csv["os"].iloc[0] == "android"
    assert pd.isnull(df_csv["percentil"].iloc[0])
    assert df_csv["valor"].isnull().sum() == 0


def test_limpiar_bloques_tipos_mixtos(tmp_path: Path) -> None:
    """Comprueba consistencia de esquema en Parquet con bloques de tipos mixtos."""
    csv_origen = tmp_path / "mixto.csv"
    csv_origen.write_text(
        "id,entero,texto\n1,10,\n2,20,\n3,,Android\n4,40,iOS\n5,50, android \n6,60, iOS \n",
        encoding="utf-8",
    )

    limpiador = LimpiadorDatos(csv_origen, directorio_salida=tmp_path / "out", chunk_size=2)
    salidas = limpiador.limpiar(
        {
            "texto": {"texto": ["strip", "lower"]},
            "nulos": {"texto": {"valor_fijo": "desconocido"}},
        }
    )

    df_pq = pd.read_parquet(salidas["parquet"])
    assert len(df_pq) == 6
    assert df_pq["texto"].tolist() == ["desconocido", "desconocido", "android", "ios", "android", "ios"]


def test_polimorfismo_base_dataset(tmp_path: Path) -> None:
    """Comprueba herencia y polimorfismo mediante BaseDataset.ejecutar()."""
    csv_origen = tmp_path / "poli.csv"
    csv_origen.write_text("a,b\n1,x\n2,y\n", encoding="utf-8")

    auditor = AuditorDatos(csv_origen)
    limpiador = LimpiadorDatos(csv_origen, directorio_salida=tmp_path / "out")

    assert isinstance(auditor, BaseDataset)
    assert isinstance(limpiador, BaseDataset)

    resumen = auditor.ejecutar(generar_graficos=False, imprimir=False)
    salidas = limpiador.ejecutar({"duplicados": "eliminar_exactos"}, resumen=resumen)
    assert salidas["parquet"].exists()


def test_encapsulacion_y_validacion_properties(tmp_path: Path) -> None:
    """Comprueba la encapsulacion y validacion mediante @property en BaseDataset."""
    csv_origen = tmp_path / "prop.csv"
    csv_origen.write_text("a,b\n1,x\n", encoding="utf-8")

    with pytest.raises(ErrorDatos):
        AuditorDatos(csv_origen, chunk_size=0)

    with pytest.raises(ErrorDatos):
        AuditorDatos(csv_origen, umbral_grande_mb=-1.0)

    auditor = AuditorDatos(csv_origen)
    with pytest.raises(ErrorDatos):
        auditor.chunk_size = -10

    with pytest.raises(ErrorDatos):
        auditor.umbral_grande_mb = -5

    assert auditor.tamaño_mb >= 0.0
    with pytest.raises(AttributeError):
        auditor.tamaño_mb = 10.0
