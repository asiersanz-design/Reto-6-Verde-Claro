"""Modulo de auditoria exploratoria de datasets CSV para el Reto 6.

Dataset de entrada: cualquier CSV en ``data/`` (por ejemplo,
``data/minipuzzles_eventos_compra.csv`` o ``data/minipuzzles_eventos_juego.csv``).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import missingno as msno
import pandas as pd


class ErrorDatos(Exception):
    """Excepcion personalizada para errores de carga, auditoria o limpieza."""


class BaseDataset:
    """Clase base para trabajar con datasets CSV usando ``pd.read_csv``.

    :param ruta_entrada: Ruta al fichero CSV de origen.
    :type ruta_entrada: str | Path
    :param chunk_size: Filas por bloque al leer archivos grandes.
    :type chunk_size: int
    :param columnas: Columnas opcionales a cargar con ``usecols``.
    :type columnas: list[str] | None
    :param umbral_grande_mb: Tamano en MB a partir del cual el archivo se trata como grande.
    :type umbral_grande_mb: float
    :raises ErrorDatos: Si el archivo no existe.
    """

    def __init__(
        self,
        ruta_entrada,
        chunk_size=200_000,
        columnas=None,
        umbral_grande_mb=100.0,
    ):
        self.ruta_entrada = ruta_entrada
        self.chunk_size = chunk_size
        self.columnas = columnas
        self.umbral_grande_mb = umbral_grande_mb

    @property
    def ruta_entrada(self):
        """Devuelve la ruta al fichero CSV de origen.

        :return: Ruta del CSV de entrada.
        :rtype: Path
        """
        return self._ruta_entrada

    @ruta_entrada.setter
    def ruta_entrada(self, valor):
        ruta = Path(valor)
        if not ruta.exists() or not ruta.is_file():
            raise ErrorDatos(f"No se encuentra el archivo: {ruta}")
        self._ruta_entrada = ruta

    @property
    def chunk_size(self):
        """Devuelve el numero de filas por bloque.

        :return: Tamano de bloque.
        :rtype: int
        """
        return self._chunk_size

    @chunk_size.setter
    def chunk_size(self, valor):
        if isinstance(valor, bool) or not isinstance(valor, int) or valor <= 0:
            raise ErrorDatos("chunk_size debe ser un entero mayor que 0.")
        self._chunk_size = valor

    @property
    def umbral_grande_mb(self):
        """Devuelve el umbral en MB para tratar un CSV como grande.

        :return: Umbral en MB.
        :rtype: float
        """
        return self._umbral_grande_mb

    @umbral_grande_mb.setter
    def umbral_grande_mb(self, valor):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or valor < 0:
            raise ErrorDatos("umbral_grande_mb debe ser mayor o igual que 0.")
        self._umbral_grande_mb = float(valor)

    @property
    def tamano_mb(self):
        """Calcula el tamano del fichero CSV en megabytes (solo lectura).

        :return: Tamano en MB.
        :rtype: float
        """
        return self._ruta_entrada.stat().st_size / (1024 * 1024)

    def es_grande(self):
        """Indica si el CSV supera ``umbral_grande_mb``.

        :return: ``True`` si el archivo supera el umbral en MB.
        :rtype: bool
        """
        return self.tamano_mb > self.umbral_grande_mb

    def leer_bloques(self):
        """Abre el CSV por bloques con ``pd.read_csv``.

        :return: Iterador de DataFrames por bloque.
        :raises ErrorDatos: Si ocurre un error al leer el CSV.
        """
        try:
            return pd.read_csv(
                self.ruta_entrada,
                chunksize=self.chunk_size,
                usecols=self.columnas,
                low_memory=False,
            )
        except Exception as exc:
            raise ErrorDatos(f"Error leyendo {self.ruta_entrada}: {exc}") from exc

    def ejecutar(self, *args, **kwargs):
        """Metodo comun que implementa cada clase hija."""
        raise NotImplementedError("Cada clase hija debe implementar ejecutar().")


class AuditorDatos(BaseDataset):
    """Audita un CSV mostrando muestra, ``describe()``, duplicados, nulos y ``missingno``."""

    GUIA_REGLAS = {
        "columnas": ["mantener", "eliminar", "renombrar"],
        "reemplazar": "dict[col, dict[valor_origen, valor_destino]]",
        "texto": ["strip", "lower", "upper"],
        "tipos": "dict[col, tipo_destino]",
        "duplicados": ["eliminar_exactos", "eliminar_por_clave", "mantener"],
        "outliers": ["recortar_iqr", "eliminar_iqr", "a_nulo", "ignorar"],
        "nulos": ["eliminar_filas", "eliminar_columna", "media", "mediana", "moda", "valor_fijo"],
    }

    def _elegir_5_trozos(self, muestras):
        """Selecciona 5 trozos equidistantes a partir de las muestras recogidas."""
        if not muestras:
            return []
        if len(muestras) < 5:
            df = pd.concat(muestras, ignore_index=True)
            n = min(5, len(df))
            tam = max(1, len(df) // n)
            return [
                (f"Trozo {i + 1}/{n}", df.iloc[i * tam : None if i == n - 1 else (i + 1) * tam])
                for i in range(n)
            ]

        ultimo = len(muestras) - 1
        indices = [0, ultimo // 4, ultimo // 2, (3 * ultimo) // 4, ultimo]
        return [(f"Trozo {i + 1}/5", muestras[idx]) for i, idx in enumerate(indices)]

    def _calcular_estadisticos(self, df_ref):
        """Calcula media, mediana, moda y outliers (IQR) para cada columna."""
        estadisticos = {}
        outliers = {}

        for col in df_ref.columns:
            serie = df_ref[col].dropna()
            modas = serie.mode()
            moda = modas.iloc[0] if not modas.empty else None

            es_numerica = pd.api.types.is_numeric_dtype(df_ref[col]) and not pd.api.types.is_bool_dtype(df_ref[col])
            if not es_numerica or serie.empty:
                estadisticos[col] = {"moda": moda}
                continue

            q1 = float(serie.quantile(0.25))
            q3 = float(serie.quantile(0.75))
            iqr = q3 - q1
            lim_inf = q1 - 1.5 * iqr
            lim_sup = q3 + 1.5 * iqr
            n_out = int(((serie < lim_inf) | (serie > lim_sup)).sum())

            estadisticos[col] = {
                "media": float(serie.mean()),
                "mediana": float(serie.median()),
                "moda": moda,
            }
            outliers[col] = {
                "limite_inferior": lim_inf,
                "limite_superior": lim_sup,
                "n_outliers": n_out,
                "pct_outliers": round(100.0 * n_out / len(serie), 2),
            }
        return estadisticos, outliers

    def generar_missingno(self, trozos_previos=None, filas_por_trozo=10_000):
        """Muestra la matriz ``missingno`` completa o en 5 trozos equidistantes.

        :param trozos_previos: Muestras ya leidas en ``auditar()`` para no releer el CSV.
        :type trozos_previos: list | None
        :param filas_por_trozo: Filas maximas por trozo si el archivo es grande.
        :type filas_por_trozo: int
        :return: Lista de figuras generadas.
        :rtype: list
        """
        if trozos_previos is not None:
            lista = trozos_previos
        elif not self.es_grande():
            df = pd.read_csv(self.ruta_entrada, usecols=self.columnas, low_memory=False)
            lista = [("completo", df)] if not df.empty else []
        else:
            muestras = [b.head(filas_por_trozo) for b in self.leer_bloques() if not b.empty]
            lista = self._elegir_5_trozos(muestras)

        figuras = []
        for etiqueta, df_grafico in lista:
            if df_grafico.empty:
                continue
            ax = msno.matrix(df_grafico)
            ax.set_title(f"{self.ruta_entrada.name} - {etiqueta}")
            figuras.append(ax.figure)
            plt.show()
        return figuras

    def mostrar_guia_reglas(self):
        """Imprime las opciones disponibles para el diccionario ``reglas``."""
        print("\n=== GUIA RAPIDA DE REGLAS ===")
        for clave, opciones in self.GUIA_REGLAS.items():
            print(f"- {clave}: {opciones}")

    def _mostrar_tabla(self, df, mostrar_indice=True):
        """Muestra un DataFrame como tabla en notebooks o como texto en consola."""
        try:
            from IPython import get_ipython
            from IPython.display import display

            if get_ipython() is not None:
                display(df)
                return
        except ImportError:
            pass
        print(df.to_string(index=mostrar_indice))

    def _imprimir_resumen(self, resumen):
        """Muestra por pantalla el resumen completo de la auditoria."""
        archivo = resumen["archivo"]
        mb = resumen["tamano_mb"]
        filas = resumen["total_filas"]
        cols = resumen["total_columnas"]
        dups = resumen["duplicados_exactos"]
        pct_dups = resumen["porcentaje_duplicados"]

        print(f"=== AUDITORIA: {archivo} ({mb} MB) ===")
        print(f"Filas: {filas:,} | Columnas: {cols}")
        print("\n--- Primeras filas ---")
        self._mostrar_tabla(resumen["muestra_inicial"], mostrar_indice=False)
        print("\n--- Describe ---")
        self._mostrar_tabla(resumen["describe"], mostrar_indice=True)

        print("\n--- Duplicados ---")
        estado_dups = "Si" if dups > 0 else "No"
        print(f"Hay duplicados exactos: {estado_dups} ({dups:,} filas | {pct_dups:.2f}%)")

        print("\n--- Nulos por columna (mayor a menor) ---")
        tabla = resumen["tabla_nulos"].copy()
        tabla["nulos"] = tabla["nulos"].map(lambda v: f"{v:,}")
        tabla["porcentaje"] = tabla["porcentaje"].map(lambda v: f"{v:.2f}%")
        self._mostrar_tabla(tabla, mostrar_indice=False)

        if resumen["outliers"]:
            print("\n--- Outliers (IQR) ---")
            for col, info in resumen["outliers"].items():
                n_out = info["n_outliers"]
                pct = info["pct_outliers"]
                li = info["limite_inferior"]
                ls = info["limite_superior"]
                print(f"  - {col}: {n_out:,} ({pct}%) [rango: {li:.2f} .. {ls:.2f}]")

    def auditar(self, n_filas=5, generar_graficos=True, imprimir=True):
        """Audita el dataset leyendo por bloques con ``pd.read_csv`` y ``isnull()``.

        :param n_filas: Numero de primeras filas a mostrar.
        :type n_filas: int
        :param generar_graficos: Si es ``True``, muestra los graficos ``missingno``.
        :type generar_graficos: bool
        :param imprimir: Si es ``True``, imprime el informe y la guia de reglas.
        :type imprimir: bool
        :return: Diccionario con todas las metricas y tablas generadas.
        :rtype: dict
        :raises ErrorDatos: Si el archivo esta vacio o no puede leerse.
        """
        es_grande = self.es_grande()
        total_filas = 0
        duplicados = 0
        hashes_vistos = set()
        nulos_serie = None
        tipos = {}
        bloques_o_muestras = []
        muestra_inicial = None

        for bloque in self.leer_bloques():
            if muestra_inicial is None:
                muestra_inicial = bloque.head(n_filas).copy()

            nulos_bloque = bloque.isnull().sum()
            if nulos_serie is None:
                nulos_serie = nulos_bloque
            else:
                nulos_serie = nulos_serie.add(nulos_bloque, fill_value=0)

            for col, dtype in bloque.dtypes.items():
                nuevo = str(dtype).lower()
                actual = tipos.get(col, nuevo).lower()
                if "object" in (actual, nuevo) or "str" in actual or "str" in nuevo:
                    tipos[col] = "string"
                elif actual.startswith("float") or nuevo.startswith("float"):
                    tipos[col] = "float64"
                else:
                    tipos[col] = str(dtype)

            total_filas += len(bloque)
            hashes_lista = pd.util.hash_pandas_object(bloque, index=False).tolist()
            antes = len(hashes_vistos)
            hashes_vistos.update(hashes_lista)
            duplicados += len(hashes_lista) - (len(hashes_vistos) - antes)

            bloques_o_muestras.append(bloque.head(10_000) if es_grande else bloque)

        if nulos_serie is None or muestra_inicial is None or total_filas == 0:
            raise ErrorDatos(f"El dataset {self.ruta_entrada} esta vacio.")

        for col, cant in nulos_serie.items():
            if cant > 0 and tipos.get(col, "").startswith("int"):
                tipos[col] = "float64"

        nulos_dict = {}
        filas_tabla = []
        for col in muestra_inicial.columns:
            cant = int(nulos_serie[col])
            pct = round(100.0 * cant / total_filas, 2)
            nulos_dict[col] = {"nulos": cant, "porcentaje": pct}
            filas_tabla.append({"columna": col, "tipo": tipos.get(col, "?"), "nulos": cant, "porcentaje": pct})

        tabla_nulos = (
            pd.DataFrame(filas_tabla)
            .sort_values(by=["nulos", "columna"], ascending=[False, True])
            .reset_index(drop=True)
        )

        if es_grande:
            trozos = self._elegir_5_trozos(bloques_o_muestras)
            df_ref = pd.concat([t[1] for t in trozos], ignore_index=True)
        else:
            df_ref = pd.concat(bloques_o_muestras, ignore_index=True)
            trozos = [("completo", df_ref)]

        estadisticos, outliers = self._calcular_estadisticos(df_ref)
        figuras = (
            self.generar_missingno(trozos_previos=trozos)
            if generar_graficos
            else []
        )

        resumen = {
            "archivo": str(self.ruta_entrada),
            "tamano_mb": round(self.tamano_mb, 2),
            "total_filas": total_filas,
            "total_columnas": len(muestra_inicial.columns),
            "duplicados_exactos": duplicados,
            "porcentaje_duplicados": round(100.0 * duplicados / total_filas, 2),
            "muestra_inicial": muestra_inicial,
            "describe": df_ref.describe(),
            "tabla_nulos": tabla_nulos,
            "nulos": nulos_dict,
            "tipos": tipos,
            "outliers": outliers,
            "estadisticos": estadisticos,
            "figuras_missingno": figuras,
        }
        if imprimir:
            self._imprimir_resumen(resumen)
            self.mostrar_guia_reglas()
        return resumen

    def ejecutar(self, *args, **kwargs):
        """Ejecuta la auditoria del dataset (polimorfismo de ``BaseDataset``).

        :return: Resumen generado por ``auditar()``.
        :rtype: dict
        """
        return self.auditar(*args, **kwargs)
