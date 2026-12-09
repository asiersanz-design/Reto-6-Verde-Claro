"""Modulo de limpieza y exportacion dual (CSV y Parquet) para el Reto 6.

Dataset de entrada: cualquier CSV en ``data/`` (por ejemplo,
``data/minipuzzles_eventos_compra.csv`` o ``data/minipuzzles_eventos_juego.csv``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from auditor import AuditorDatos, BaseDataset, ErrorDatos


class LimpiadorDatos(BaseDataset):
    """Aplica reglas de tratamiento por bloques y exporta a CSV y Parquet.

    :param ruta_entrada: Ruta al fichero CSV de origen.
    :type ruta_entrada: str | Path
    :param directorio_salida: Carpeta donde guardar los archivos limpios.
    :type directorio_salida: str | Path
    :param chunk_size: Filas por bloque al leer archivos grandes.
    :type chunk_size: int
    :param columnas: Columnas opcionales a cargar con ``usecols``.
    :type columnas: list[str] | None
    :param umbral_grande_mb: Tamaño en MB a partir del cual el archivo se trata como grande.
    :type umbral_grande_mb: float
    """

    def __init__(
        self,
        ruta_entrada,
        directorio_salida="data/processed",
        chunk_size=200_000,
        columnas=None,
        umbral_grande_mb=100.0,
    ):
        super().__init__(ruta_entrada, chunk_size, columnas, umbral_grande_mb)
        self.directorio_salida = Path(directorio_salida)

    def rutas_salida(self):
        """Devuelve las rutas de salida ``*_limpio.csv`` y ``*_limpio.parquet``.

        :return: Diccionario con claves ``"csv"`` y ``"parquet"``.
        :rtype: dict
        """
        base = f"{self.ruta_entrada.stem}_limpio"
        return {
            "csv": self.directorio_salida / f"{base}.csv",
            "parquet": self.directorio_salida / f"{base}.parquet",
        }

    def validar_reglas(self, reglas):
        """Valida que las secciones de ``reglas`` sean validas.

        :param reglas: Diccionario con las reglas de limpieza.
        :type reglas: dict
        :raises ErrorDatos: Si existe alguna seccion no reconocida.
        """
        desconocidas = set(reglas.keys()) - set(AuditorDatos.GUIA_REGLAS.keys())
        if desconocidas:
            raise ErrorDatos(f"Secciones no validas en reglas: {sorted(desconocidas)}")

    def _limpiar_bloque(self, df, reglas, resumen, hashes_vistos):
        """Aplica todas las reglas de limpieza a un bloque del dataset."""
        cols_cfg = reglas.get("columnas", {})
        if "mantener" in cols_cfg:
            df = df[[c for c in cols_cfg["mantener"] if c in df.columns]]
        if "eliminar" in cols_cfg:
            df = df.drop(columns=[c for c in cols_cfg["eliminar"] if c in df.columns])
        if "renombrar" in cols_cfg:
            df = df.rename(columns=cols_cfg["renombrar"])

        for col, mapa in reglas.get("reemplazar", {}).items():
            if col in df.columns:
                df[col] = df[col].replace({k: (np.nan if v is None else v) for k, v in mapa.items()})

        cols_outliers = set(reglas.get("outliers", {}).keys())
        cols_drop_na = [
            col for col, acc in reglas.get("nulos", {}).items()
            if acc == "eliminar_filas" and col in df.columns and col not in cols_outliers
        ]
        cols_drop_na_set = set(cols_drop_na)
        if cols_drop_na:
            df = df.dropna(subset=cols_drop_na)

        for col, ops in reglas.get("texto", {}).items():
            if col not in df.columns:
                continue
            serie = df[col].astype("string")
            lista_ops = [ops] if isinstance(ops, str) else list(ops)
            for op in lista_ops:
                if op == "strip":
                    serie = serie.str.strip()
                elif op == "lower":
                    serie = serie.str.lower()
                elif op == "upper":
                    serie = serie.str.upper()
                else:
                    raise ErrorDatos(f"Operacion de texto no valida: {op}")
            df[col] = serie

        for col, tipo in reglas.get("tipos", {}).items():
            if col in df.columns:
                if str(tipo).startswith("datetime"):
                    serie_fecha = df[col].astype("string").str.replace(" UTC", "", regex=False)
                    df[col] = pd.to_datetime(serie_fecha, format="ISO8601", errors="coerce")
                else:
                    df[col] = df[col].astype(tipo)

        dup_cfg = reglas.get("duplicados", "mantener")
        if dup_cfg != "mantener":
            if dup_cfg == "eliminar_exactos":
                subset = None
            elif isinstance(dup_cfg, dict) and dup_cfg.get("modo") == "eliminar_por_clave":
                subset = [c for c in dup_cfg.get("subset", []) if c in df.columns]
            else:
                raise ErrorDatos(f"Regla de duplicados no valida: {dup_cfg}")

            df = df.drop_duplicates(subset=subset)
            df_clave = df if subset is None else df[subset]
            hashes_lista = pd.util.hash_pandas_object(df_clave, index=False).tolist()
            if hashes_vistos.isdisjoint(hashes_lista):
                hashes_vistos.update(hashes_lista)
            else:
                mascara = [h not in hashes_vistos for h in hashes_lista]
                hashes_vistos.update(hashes_lista)
                df = df.loc[mascara].copy()

        for col, accion in reglas.get("outliers", {}).items():
            if col not in df.columns or accion == "ignorar":
                continue
            info_out = resumen.get("outliers", {}).get(col)
            if not info_out:
                serie = df[col].dropna()
                if serie.empty:
                    continue
                q1, q3 = float(serie.quantile(0.25)), float(serie.quantile(0.75))
                li, ls = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            else:
                li, ls = info_out["limite_inferior"], info_out["limite_superior"]

            if accion == "recortar_iqr":
                df[col] = df[col].clip(lower=li, upper=ls)
            elif accion == "eliminar_iqr":
                df = df[df[col].isnull() | ((df[col] >= li) & (df[col] <= ls))]
            elif accion == "a_nulo":
                df.loc[(df[col] < li) | (df[col] > ls), col] = np.nan
            else:
                raise ErrorDatos(f"Accion de outliers no valida: {accion}")

        for col, accion in reglas.get("nulos", {}).items():
            if col not in df.columns:
                continue
            if accion == "eliminar_columna":
                df = df.drop(columns=[col])
            elif accion == "eliminar_filas":
                if col not in cols_drop_na_set:
                    df = df.dropna(subset=[col])
            elif isinstance(accion, dict) and "valor_fijo" in accion:
                df[col] = df[col].fillna(accion["valor_fijo"])
            elif accion in ("media", "mediana", "moda"):
                val = resumen.get("estadisticos", {}).get(col, {}).get(accion)
                if val is not None:
                    df[col] = df[col].fillna(val)
            else:
                raise ErrorDatos(f"Accion de nulos no valida para {col}: {accion}")
        return df

    def _preparar_homogeneizacion(self, reglas, resumen):
        """Calcula una sola vez los tipos destino para homogeneizar todos los bloques."""
        renombrar = reglas.get("columnas", {}).get("renombrar", {})
        tipos_glob = {renombrar.get(k, k): v for k, v in resumen.get("tipos", {}).items()}
        nulos_glob = {renombrar.get(k, k): v for k, v in resumen.get("nulos", {}).items()}
        explicitos = set(reglas.get("tipos", {}).keys())

        cols_float = set()
        for col, tipo in tipos_glob.items():
            t = tipo.lower()
            if t.startswith("float") or (t.startswith("int") and nulos_glob.get(col, {}).get("nulos", 0) > 0):
                cols_float.add(col)

        for col, mapa in reglas.get("reemplazar", {}).items():
            if tipos_glob.get(col, "").lower() not in ("string", "object", "bool") and any(
                v is None or isinstance(v, float) for v in mapa.values()
            ):
                cols_float.add(col)

        for col, act in reglas.get("outliers", {}).items():
            if act in ("recortar_iqr", "a_nulo") and tipos_glob.get(col, "").lower() not in ("string", "object"):
                cols_float.add(col)

        for col, act in reglas.get("nulos", {}).items():
            es_float = act in ("media", "mediana") or (
                isinstance(act, dict) and isinstance(act.get("valor_fijo"), float)
            )
            if es_float and tipos_glob.get(col, "").lower() not in ("string", "object"):
                cols_float.add(col)

        return tipos_glob, explicitos, cols_float

    def _homogeneizar_tipos(self, df, config_tipos):
        """Asegura tipos consistentes entre bloques para exportar a Parquet sin errores."""
        tipos_glob, explicitos, cols_float = config_tipos
        for col in df.columns:
            if col in explicitos:
                continue
            if tipos_glob.get(col, "").lower() in ("string", "object") or df[col].dtype == "object":
                if str(df[col].dtype) != "string":
                    df[col] = df[col].astype("string")
            elif col in cols_float and pd.api.types.is_numeric_dtype(df[col]):
                if df[col].dtype != np.float64:
                    df[col] = df[col].astype("float64")
        return df

    def limpiar(self, reglas, resumen=None, guardar_csv=True):
        """Limpia el CSV por bloques y exporta a ``*_limpio.parquet`` y opcionalmente ``*_limpio.csv``.

        :param reglas: Diccionario con las reglas de limpieza.
        :type reglas: dict
        :param resumen: Resumen opcional devuelto previamente por ``AuditorDatos.auditar()``.
        :type resumen: dict | None
        :param guardar_csv: Si es ``True``, exporta tambien en CSV usando PyArrow.
        :type guardar_csv: bool
        :return: Diccionario con rutas generadas en ``csv`` y ``parquet``.
        :rtype: dict
        :raises ErrorDatos: Si las reglas contienen opciones invalidas.
        """
        self.validar_reglas(reglas)
        self.directorio_salida.mkdir(parents=True, exist_ok=True)
        salidas = self.rutas_salida()
        if resumen is None:
            auditor = AuditorDatos(self.ruta_entrada, self.chunk_size, self.columnas, self.umbral_grande_mb)
            resumen = auditor.auditar(generar_graficos=False, imprimir=False)

        config_tipos = self._preparar_homogeneizacion(reglas, resumen)
        hashes_vistos = set()
        primer_bloque = True
        writer_pq = None
        writer_csv = None
        esquema = None
        respaldo_vacio = None

        try:
            for bloque in self.leer_bloques():
                limpio = self._limpiar_bloque(bloque, reglas, resumen, hashes_vistos)
                limpio = self._homogeneizar_tipos(limpio, config_tipos)
                if limpio.empty:
                    if primer_bloque:
                        respaldo_vacio = limpio
                    continue

                if esquema is None:
                    tabla = pa.Table.from_pandas(limpio, preserve_index=False)
                    esquema = tabla.schema
                    writer_pq = pq.ParquetWriter(salidas["parquet"], esquema)
                    if guardar_csv:
                        writer_csv = pacsv.CSVWriter(salidas["csv"], esquema)
                else:
                    tabla = pa.Table.from_pandas(limpio, schema=esquema, preserve_index=False, safe=False)

                writer_pq.write_table(tabla)
                if writer_csv is not None:
                    writer_csv.write_table(tabla)
                primer_bloque = False

            if primer_bloque and respaldo_vacio is not None:
                tabla = pa.Table.from_pandas(respaldo_vacio, preserve_index=False)
                writer_pq = pq.ParquetWriter(salidas["parquet"], tabla.schema)
                writer_pq.write_table(tabla)
                if guardar_csv:
                    writer_csv = pacsv.CSVWriter(salidas["csv"], tabla.schema)
                    writer_csv.write_table(tabla)
        finally:
            if writer_pq is not None:
                writer_pq.close()
            if writer_csv is not None:
                writer_csv.close()

        if guardar_csv:
            ruta_csv = salidas["csv"]
            print(f"Guardado CSV limpio: {ruta_csv}")
        ruta_pq = salidas["parquet"]
        print(f"Guardado Parquet limpio: {ruta_pq}")
        return salidas

    def ejecutar(self, reglas, resumen=None, guardar_csv=True):
        """Ejecuta la limpieza del dataset (polimorfismo de ``BaseDataset``).

        :param reglas: Diccionario con las reglas de limpieza.
        :type reglas: dict
        :param resumen: Resumen previo de ``AuditorDatos.auditar()``.
        :type resumen: dict | None
        :param guardar_csv: Si es ``True``, exporta tambien en CSV.
        :type guardar_csv: bool
        :return: Rutas de salida ``csv`` y ``parquet``.
        :rtype: dict
        """
        return self.limpiar(reglas, resumen=resumen, guardar_csv=guardar_csv)
