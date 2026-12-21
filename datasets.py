"""Generacion simplificada de los datasets por usuario (Fuga, Clustering y VIP).

Datasets de entrada: ficheros limpios en ``data/processed/minipuzzles_*_limpio.parquet``.
"""

from pathlib import Path

import pandas as pd

from auditor import ErrorDatos

TIPOS_CLIENTE = {
    "free": "Free", "free_consumibles": "Free",
    "vip": "VIP", "vip_consumibles": "VIP", "playpass": "Play Pass",
}


class BaseTabla:
    """Clase base para leer un Parquet por fechas y agruparlo a 1 fila por usuario.

    :param ruta: Ruta al fichero ``.parquet`` limpio.
    :type ruta: str | Path
    :raises ErrorDatos: Si la ruta no existe o no es un archivo Parquet.
    """

    COLUMNAS = ["user_pseudo_id", "table_date"]
    AGGS = {}

    def __init__(self, ruta):
        self.ruta = ruta

    @property
    def ruta(self):
        """Devuelve la ruta validada del Parquet."""
        return self._ruta

    @ruta.setter
    def ruta(self, valor):
        archivo = Path(valor)
        if not archivo.is_file() or archivo.suffix.lower() != ".parquet":
            raise ErrorDatos(f"Archivo Parquet no valido: {archivo}")
        self._ruta = archivo

    def leer(self, inicio=None, fin=None, columnas=None):
        """Carga solo las columnas pedidas filtrando ``table_date`` en PyArrow."""
        f_ini = pd.Timestamp(inicio) if inicio is not None else None
        f_fin = pd.Timestamp(fin) if fin is not None else None
        if f_ini is not None and f_fin is not None and f_ini > f_fin:
            raise ErrorDatos("La fecha de inicio no puede ser posterior a la de fin.")

        filtros = []
        if f_ini is not None:
            filtros.append(("table_date", ">=", f_ini))
        if f_fin is not None:
            filtros.append(("table_date", "<=", f_fin))
        try:
            df = pd.read_parquet(self._ruta, columns=columnas or self.COLUMNAS, filters=filtros or None)
        except Exception as exc:
            raise ErrorDatos(f"Error leyendo {self._ruta}: {exc}") from exc
        return df.dropna(subset=["user_pseudo_id"])

    def usuarios(self, inicio, fin):
        """Devuelve los ``user_pseudo_id`` con actividad entre ``inicio`` y ``fin``."""
        return set(self.leer(inicio, fin, ["user_pseudo_id", "table_date"])["user_pseudo_id"].unique())

    def _cargar_base(self, inicio, fin):
        return self.leer(inicio, fin)

    def _preparar(self, df, inicio, fin):
        return df

    def _completar(self, res, df, inicio, fin):
        return res

    def agrupar(self, inicio, fin):
        """Agrupa la tabla en ``[inicio, fin]`` devolviendo una fila por usuario."""
        df = self._cargar_base(inicio, fin)
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])
        df = self._preparar(df, inicio, fin)
        res = df.groupby("user_pseudo_id", observed=True).agg(**self.AGGS).reset_index()
        return self._completar(res, df, inicio, fin)


class TablaJuego(BaseTabla):
    """Variables de actividad y perfil desde ``minipuzzles_eventos_juego``."""

    COLUMNAS = [
        "user_pseudo_id", "table_date", "timestamp", "user_type", "user_level", "games_played",
        "ads_watched", "total_purchases", "hearts", "dices", "watches", "days_since_install",
        "played_day", "relaxed_mode", "game_id", "end_reason", "time_to_end", "is_fav",
        "percentil", "weekly_goals", "session_id", "geo_country", "device_os", "device_category", "ua_medium",
    ]
    AGGS = {
        "num_partidas": ("game_id", "count"), "dias_jugados": ("table_date", "nunique"),
        "num_sesiones": ("session_id", "nunique"), "juegos_distintos": ("game_id", "nunique"),
        "partidas_ult_3d": ("ult_3d", "sum"), "tasa_abandono": ("abandona", "mean"),
        "uso_relax": ("modo_relax", "mean"), "uso_favoritos": ("is_fav", "mean"),
        "tiempo_medio": ("time_to_end", "mean"), "percentil_medio": ("percentil", "mean"),
        "ultimo_dia": ("table_date", "max"), "_ultima_partida": ("timestamp", "max"),
        "user_level": ("user_level", "max"), "games_played": ("games_played", "max"),
        "ads_watched": ("ads_watched", "max"), "total_purchases": ("total_purchases", "max"),
        "played_day": ("played_day", "max"), "days_since_install": ("days_since_install", "max"),
        "weekly_goals": ("weekly_goals", "max"),
    }
    COLS_ULTIMO = ["hearts", "dices", "watches", "geo_country", "device_os", "device_category", "ua_medium"]

    def _preparar(self, df, inicio, fin):
        df["abandona"] = (df["end_reason"] == "quit").astype(float)
        df["modo_relax"] = (df["relaxed_mode"] == "relax").astype(float)
        df["ult_3d"] = (df["table_date"] >= (pd.Timestamp(fin) - pd.Timedelta(days=2))).astype(int)
        df["percentil"] = df["percentil"].where(df["percentil"] >= 0)
        return df

    def _completar(self, res, df, inicio, fin):
        idx_ult = df.groupby("user_pseudo_id", observed=True)["timestamp"].idxmax()
        ult = df.loc[idx_ult, ["user_pseudo_id"] + self.COLS_ULTIMO]
        res = res.merge(ult, on="user_pseudo_id", how="left")

        validos = df[df["user_type"] != "Desconocido"]
        if not validos.empty:
            idx_tipo = validos.groupby("user_pseudo_id", observed=True)["timestamp"].idxmax()
            mapa_tipo = validos.loc[idx_tipo].set_index("user_pseudo_id")["user_type"]
            res["tipo_juego"] = res["user_pseudo_id"].map(mapa_tipo)
        else:
            res["tipo_juego"] = pd.NA

        res["dias_sin_jugar"] = (pd.Timestamp(fin) - res["ultimo_dia"]).dt.days
        return res.drop(columns=["ultimo_dia"])


class TablaRetos(BaseTabla):
    """Variables del modo retos desde ``minipuzzles_eventos_retos``."""

    COLUMNAS = ["user_pseudo_id", "table_date", "user_type", "challenge_id", "end_reason", "attempt", "time_to_complete", "clocks_used"]
    AGGS = {
        "num_retos": ("challenge_id", "count"), "tasa_victoria_retos": ("gana", "mean"),
        "intentos_medios": ("attempt", "mean"), "tiempo_medio_retos": ("time_to_complete", "mean"),
        "relojes_usados": ("clocks_used", "sum"),
    }

    def _preparar(self, df, inicio, fin):
        df["gana"] = (df["end_reason"] == "win").astype(float)
        return df

    def _completar(self, res, df, inicio, fin):
        tipo = df[df["user_type"] != "Desconocido"].groupby("user_pseudo_id", observed=True)["user_type"].last()
        res["tipo_retos"] = res["user_pseudo_id"].map(tipo)
        return res


class TablaAnuncios(BaseTabla):
    """Variables publicitarias desde ``minipuzzles_eventos_anuncios``."""

    COLUMNAS = ["user_pseudo_id", "table_date", "ad_type", "ad_value"]
    AGGS = {"num_anuncios": ("ad_value", "size"), "ingresos_anuncios": ("ad_value", "sum"), "tasa_rewarded": ("recompensado", "mean")}

    def _preparar(self, df, inicio, fin):
        df["recompensado"] = (df["ad_type"] == "rewarded").astype(float)
        return df


class TablaCompras(BaseTabla):
    """Variables de compras desde ``minipuzzles_eventos_compra``."""

    COLUMNAS = ["user_pseudo_id", "table_date", "product_type", "offer_type", "usd_value"]
    AGGS = {"num_compras": ("product_type", "size"), "gasto_usd": ("usd_value", "sum"), "compras_vip": ("vip", "sum"), "tasa_ofertas": ("oferta", "mean")}

    def _preparar(self, df, inicio, fin):
        df["vip"] = (df["product_type"] == "vip").astype(int)
        df["oferta"] = (df["offer_type"] == "oferta").astype(float)
        return df


class TablaHistorial(BaseTabla):
    """Aperturas, acumulados ``*_to_date`` y desinstalaciones hasta ``fin``."""

    COLUMNAS = [
        "user_pseudo_id", "table_date", "purchases_to_date", "vip_purchases_to_date",
        "ad_revenue_to_date", "total_revenue_to_date", "purchase_segment", "app_remove_data",
    ]
    AGGS = {"_fecha_baja": ("_baja_dt", "max")}
    COLS_ULTIMO = [
        "purchases_to_date", "vip_purchases_to_date",
        "ad_revenue_to_date", "total_revenue_to_date", "purchase_segment",
    ]

    def _cargar_base(self, inicio, fin):
        return self.leer(None, fin)

    def _preparar(self, df, inicio, fin):
        df["_baja_dt"] = pd.to_datetime(df["app_remove_data"], errors="coerce")
        return df

    def _completar(self, res, df, inicio, fin):
        idx_ult = df.groupby("user_pseudo_id", observed=True)["table_date"].idxmax()
        ult = df.loc[idx_ult, ["user_pseudo_id"] + self.COLS_ULTIMO]
        res = res.merge(ult, on="user_pseudo_id", how="left")
        abiertos = df[df["table_date"] >= pd.Timestamp(inicio)].groupby("user_pseudo_id", observed=True)["table_date"].nunique()
        res["dias_abiertos"] = res["user_pseudo_id"].map(abiertos).fillna(0).astype(int)
        return res


class GeneradorDatasets:
    """Une las 5 tablas por usuario y genera los archivos de Fuga, Clustering y VIP.

    :param carpeta_datos: Carpeta que contiene los archivos ``*_limpio.parquet``.
    :type carpeta_datos: str | Path
    """

    FUENTES = {
        "juego": ("minipuzzles_eventos_juego_limpio.parquet", TablaJuego),
        "retos": ("minipuzzles_eventos_retos_limpio.parquet", TablaRetos),
        "anuncios": ("minipuzzles_eventos_anuncios_limpio.parquet", TablaAnuncios),
        "compra": ("minipuzzles_eventos_compra_limpio.parquet", TablaCompras),
        "historial": ("minipuzzles_historial_compras_limpio.parquet", TablaHistorial),
    }
    SEMANAS = [
        ("train_1", "2026-08-31", "2026-09-06", "2026-09-07", "2026-09-13"),
        ("train_2", "2026-09-07", "2026-09-13", "2026-09-14", "2026-09-20"),
        ("test", "2026-09-17", "2026-09-23", "2026-09-24", "2026-09-30"),
        ("prevision", "2026-09-24", "2026-09-30", None, None),
    ]
    CONTEOS_A_CERO = [
        "num_retos", "relojes_usados", "num_anuncios", "ingresos_anuncios", "num_compras", "gasto_usd",
        "compras_vip", "dias_abiertos", "purchases_to_date", "vip_purchases_to_date", "ad_revenue_to_date", "total_revenue_to_date",
    ]

    def __init__(self, carpeta_datos="data/processed"):
        carpeta = Path(carpeta_datos)
        self.tablas = {
            nombre: clase(carpeta / archivo)
            for nombre, (archivo, clase) in self.FUENTES.items()
            if nombre == "juego" or (carpeta / archivo).exists()
        }

    def _exportar(self, tablas, carpeta_salida, prefijo):
        salida = Path(carpeta_salida)
        salida.mkdir(parents=True, exist_ok=True)
        for clave, df in tablas.items():
            df.to_parquet(salida / f"{prefijo}_{clave}.parquet", index=False)

    def crear_periodo(self, obs_ini, obs_fin, etq_ini=None, etq_fin=None, semana=None, quitar_desinstalados=False):
        """Crea la tabla por usuario en ``[obs_ini, obs_fin]`` y opcionalmente la etiqueta ``fuga``."""
        f_ini, f_fin = pd.Timestamp(obs_ini), pd.Timestamp(obs_fin)
        if etq_ini is not None and pd.Timestamp(etq_ini) <= f_fin:
            raise ErrorDatos("La etiqueta debe comenzar despues de obs_fin.")

        df = self.tablas["juego"].agrupar(f_ini, f_fin)
        if df.empty:
            return df
        for nombre in ("retos", "anuncios", "compra", "historial"):
            if nombre in self.tablas:
                extra = self.tablas[nombre].agrupar(f_ini, f_fin)
                if not extra.empty:
                    df = df.merge(extra, on="user_pseudo_id", how="left")

        if quitar_desinstalados and "_fecha_baja" in df.columns:
            cierre = f_fin + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            baja_confirmada = df["_fecha_baja"].notna() & (df["_fecha_baja"] <= cierre) & (df["_ultima_partida"] <= df["_fecha_baja"])
            df = df[~baja_confirmada].copy()

        for col in self.CONTEOS_A_CERO:
            df[col] = df[col].fillna(0) if col in df.columns else 0

        seg = df["tipo_juego"].map(TIPOS_CLIENTE)
        if "tipo_retos" in df.columns:
            seg = seg.fillna(df["tipo_retos"].map(TIPOS_CLIENTE))
        es_vip = (df["compras_vip"] > 0) | (df["vip_purchases_to_date"] > 0)
        df["segmento_cliente"] = seg.mask(seg.isna() & es_vip, "VIP").fillna("Free")

        dias = int((f_fin - f_ini).days) + 1
        df["dias_en_periodo"] = (df["days_since_install"].fillna(dias) + 1).clip(1, dias)
        df["total_partidas"] = df["num_partidas"] + df["num_retos"]
        df["media_partidas_dia"] = df["total_partidas"] / df["dias_en_periodo"]
        df["peso_ult_3d"] = df["partidas_ult_3d"] / (df["num_partidas"] + 1.0)
        df["dias_abiertos_sin_jugar"] = (df["dias_abiertos"] - df["dias_jugados"]).clip(lower=0)
        df["juega_retos"] = (df["num_retos"] > 0).astype(int)
        df["ve_anuncios"] = (df["num_anuncios"] > 0).astype(int)
        df["ha_comprado"] = (df["num_compras"] > 0).astype(int)

        df = df.drop(columns=[c for c in ("tipo_juego", "tipo_retos", "purchase_segment", "_fecha_baja", "_ultima_partida") if c in df.columns])
        if semana is not None:
            df.insert(1, "semana", semana)

        if etq_ini is not None:
            activos = self.tablas["juego"].usuarios(etq_ini, etq_fin)
            if "retos" in self.tablas:
                activos |= self.tablas["retos"].usuarios(etq_ini, etq_fin)
            df["fuga"] = (~df["user_pseudo_id"].isin(activos)).astype(int)

        return df.reset_index(drop=True)

    def generar_fuga(self, carpeta_salida="data/dataset modelos", guardar=True):
        """Genera ``train``, ``test`` y ``prevision`` (7 + 7 dias, excluyendo bajas previas)."""
        bloques = {}
        for s, oi, of, ei, ef in self.SEMANAS:
            print(f"Procesando ventana {s} ({oi} -> {of})...")
            bloques[s] = self.crear_periodo(oi, of, ei, ef, s, quitar_desinstalados=True)
        datos = {"train": pd.concat([bloques["train_1"], bloques["train_2"]], ignore_index=True), "test": bloques["test"], "prevision": bloques["prevision"]}
        if guardar:
            self._exportar(datos, carpeta_salida, "dataset_fuga")
        return datos

    def generar_clustering(self, carpeta_salida="data/dataset modelos", guardar=True):
        """Genera 1 fila por jugador en todo septiembre (conservando desinstalados)."""
        print("Procesando clustering (mes completo)...")
        df = self.crear_periodo("2026-08-31", "2026-09-30", quitar_desinstalados=False)
        if guardar:
            salida = Path(carpeta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            df.to_parquet(salida / "dataset_clustering.parquet", index=False)
        return df

    def generar_vip(self, carpeta_salida="data/dataset modelos", guardar=True, datos_fuga=None):
        """Filtra usuarios Free y etiqueta ``pasa_a_vip`` en los 7 dias siguientes."""
        if datos_fuga is None:
            datos_fuga = self.generar_fuga(carpeta_salida, guardar=False)
        tr = datos_fuga["train"].drop(columns=["fuga"], errors="ignore")
        bloques = {"train_1": tr[tr["semana"] == "train_1"], "train_2": tr[tr["semana"] == "train_2"], "test": datos_fuga["test"].drop(columns=["fuga"], errors="ignore")}

        res_train, df_test = [], None
        for semana, obs_ini, obs_fin, etq_ini, etq_fin in self.SEMANAS[:3]:
            df = bloques[semana]
            df = df[df["segmento_cliente"] == "Free"].copy() if not df.empty else df.copy()
            if not df.empty:
                j_fut = self.tablas["juego"].leer(etq_ini, etq_fin, ["user_pseudo_id", "user_type"])
                nuevos_vip = set(j_fut[j_fut["user_type"].isin(["vip", "vip_consumibles"])]["user_pseudo_id"])
                if "compra" in self.tablas:
                    c_fut = self.tablas["compra"].leer(etq_ini, etq_fin, ["user_pseudo_id", "product_type"])
                    nuevos_vip |= set(c_fut[c_fut["product_type"] == "vip"]["user_pseudo_id"])
                df["pasa_a_vip"] = df["user_pseudo_id"].isin(nuevos_vip).astype(int)
            else:
                df["pasa_a_vip"] = pd.Series(dtype=int)
            if semana.startswith("train"):
                res_train.append(df)
            else:
                df_test = df

        datos = {"train": pd.concat(res_train, ignore_index=True), "test": df_test}
        if guardar:
            self._exportar(datos, carpeta_salida, "dataset_vip")
        return datos


if __name__ == "__main__":
    gen = GeneradorDatasets()
    fuga = gen.generar_fuga()
    clust = gen.generar_clustering()
    vip = gen.generar_vip(datos_fuga=fuga)
    print(f"Fuga -> train: {len(fuga['train']):,}, test: {len(fuga['test']):,}, prevision: {len(fuga['prevision']):,}")
    print(f"Clustering -> {len(clust):,} usuarios")
    print(f"VIP -> train: {len(vip['train']):,}, test: {len(vip['test']):,}")
