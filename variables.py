"""Modulo para agrupar los 5 datasets limpios a nivel de usuario.

Datasets de entrada: archivos Parquet en ``data/processed/minipuzzles_*_limpio.parquet``.
"""

from pathlib import Path

import pandas as pd

from auditor import ErrorDatos

TIPOS_CLIENTE = {
    "free": "Free",
    "free_consumibles": "Free",
    "vip": "VIP",
    "vip_consumibles": "VIP",
    "playpass": "Play Pass",
}


class BaseParquet:
    """Clase base para cargar un archivo Parquet filtrado por fechas.

    :param ruta_entrada: Ruta al archivo Parquet limpio.
    :type ruta_entrada: str | Path
    :raises ErrorDatos: Si el archivo no existe o la extension no es ``.parquet``.
    """

    COLUMNAS = ["user_pseudo_id", "table_date"]

    def __init__(self, ruta_entrada):
        self.ruta_entrada = ruta_entrada

    @property
    def ruta_entrada(self):
        """Devuelve la ruta del archivo Parquet."""
        return self._ruta_entrada

    @ruta_entrada.setter
    def ruta_entrada(self, valor):
        ruta = Path(valor)
        if not ruta.exists() or not ruta.is_file() or ruta.suffix.lower() != ".parquet":
            raise ErrorDatos(f"No se encuentra un Parquet valido en: {ruta}")
        self._ruta_entrada = ruta

    def cargar(self, inicio=None, fin=None, columnas=None):
        """Carga las columnas necesarias filtrando por ``table_date``."""
        f_ini = pd.Timestamp(inicio) if inicio is not None else None
        f_fin = pd.Timestamp(fin) if fin is not None else None
        if f_ini is not None and f_fin is not None and f_ini > f_fin:
            raise ErrorDatos("La fecha de inicio no puede ser mayor que la de fin.")

        filtros = []
        if f_ini is not None:
            filtros.append(("table_date", ">=", f_ini))
        if f_fin is not None:
            filtros.append(("table_date", "<=", f_fin))

        try:
            cols = columnas if columnas is not None else self.COLUMNAS
            df = pd.read_parquet(self._ruta_entrada, columns=cols, filters=filtros or None)
        except Exception as exc:
            raise ErrorDatos(f"Error al leer {self._ruta_entrada}: {exc}") from exc
        return df.dropna(subset=["user_pseudo_id"])

    def obtener_usuarios(self, inicio, fin):
        """Devuelve los ``user_pseudo_id`` con registros entre ``inicio`` y ``fin``."""
        df = self.cargar(inicio, fin, columnas=["user_pseudo_id", "table_date"])
        return set(df["user_pseudo_id"].unique())

    def agrupar(self, inicio, fin):
        """Agrupa los datos dejando una fila por usuario."""
        raise NotImplementedError("Cada clase hija debe implementar agrupar().")


class VariablesJuego(BaseParquet):
    """Calcula las variables por usuario de ``minipuzzles_eventos_juego``."""

    COLUMNAS = [
        "user_pseudo_id", "table_date", "timestamp", "user_type", "user_level",
        "games_played", "ads_watched", "total_purchases", "hearts", "dices", "watches",
        "days_since_install", "played_day", "relaxed_mode", "game_id", "end_reason",
        "time_to_end", "is_fav", "percentil", "weekly_goals", "session_id",
        "geo_country", "device_os", "device_category", "ua_medium",
    ]

    def agrupar(self, inicio, fin):
        f_fin = pd.Timestamp(fin)
        df = self.cargar(inicio, fin)
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])

        df = df.sort_values("timestamp")
        df["abandona"] = (df["end_reason"] == "quit").astype(float)
        df["modo_relax"] = (df["relaxed_mode"] == "relax").astype(float)
        df["ult_3d"] = (df["table_date"] >= (f_fin - pd.Timedelta(days=2))).astype(int)
        df["percentil"] = df["percentil"].where(df["percentil"] >= 0)

        validos = df[df["user_type"] != "Desconocido"]
        tipo_final = validos.groupby("user_pseudo_id", observed=True)["user_type"].last()

        res = df.groupby("user_pseudo_id", observed=True).agg(
            num_partidas=("game_id", "count"),
            dias_jugados=("table_date", "nunique"),
            num_sesiones=("session_id", "nunique"),
            juegos_distintos=("game_id", "nunique"),
            partidas_ult_3d=("ult_3d", "sum"),
            tasa_abandono=("abandona", "mean"),
            uso_relax=("modo_relax", "mean"),
            uso_favoritos=("is_fav", "mean"),
            tiempo_medio=("time_to_end", "mean"),
            percentil_medio=("percentil", "mean"),
            ultimo_dia=("table_date", "max"),
            user_level=("user_level", "max"),
            games_played=("games_played", "max"),
            ads_watched=("ads_watched", "max"),
            total_purchases=("total_purchases", "max"),
            played_day=("played_day", "max"),
            days_since_install=("days_since_install", "max"),
            weekly_goals=("weekly_goals", "max"),
            hearts=("hearts", "last"),
            dices=("dices", "last"),
            watches=("watches", "last"),
            geo_country=("geo_country", "last"),
            device_os=("device_os", "last"),
            device_category=("device_category", "last"),
            ua_medium=("ua_medium", "last"),
        ).reset_index()

        res["dias_sin_jugar"] = (f_fin - res["ultimo_dia"]).dt.days
        res["tipo_juego"] = res["user_pseudo_id"].map(tipo_final)
        return res.drop(columns=["ultimo_dia"])


class VariablesRetos(BaseParquet):
    """Calcula las variables por usuario de ``minipuzzles_eventos_retos``."""

    COLUMNAS = [
        "user_pseudo_id", "table_date", "user_type", "challenge_id",
        "end_reason", "attempt", "time_to_complete", "clocks_used",
    ]

    def agrupar(self, inicio, fin):
        df = self.cargar(inicio, fin)
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])

        df["gana"] = (df["end_reason"] == "win").astype(float)
        tipo = df[df["user_type"] != "Desconocido"].groupby("user_pseudo_id", observed=True)["user_type"].last()

        res = df.groupby("user_pseudo_id", observed=True).agg(
            num_retos=("challenge_id", "count"),
            tasa_victoria_retos=("gana", "mean"),
            intentos_medios=("attempt", "mean"),
            tiempo_medio_retos=("time_to_complete", "mean"),
            relojes_usados=("clocks_used", "sum"),
        ).reset_index()
        res["tipo_retos"] = res["user_pseudo_id"].map(tipo)
        return res


class VariablesAnuncios(BaseParquet):
    """Calcula las variables por usuario de ``minipuzzles_eventos_anuncios``."""

    COLUMNAS = ["user_pseudo_id", "table_date", "ad_type", "ad_value"]

    def agrupar(self, inicio, fin):
        df = self.cargar(inicio, fin)
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])

        df["recompensado"] = (df["ad_type"] == "rewarded").astype(float)
        return df.groupby("user_pseudo_id", observed=True).agg(
            num_anuncios=("ad_value", "size"),
            ingresos_anuncios=("ad_value", "sum"),
            tasa_rewarded=("recompensado", "mean"),
        ).reset_index()


class VariablesCompras(BaseParquet):
    """Calcula las variables por usuario de ``minipuzzles_eventos_compra``."""

    COLUMNAS = ["user_pseudo_id", "table_date", "product_type", "offer_type", "usd_value"]

    def agrupar(self, inicio, fin):
        df = self.cargar(inicio, fin)
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])

        df["vip"] = (df["product_type"] == "vip").astype(int)
        df["oferta"] = (df["offer_type"] == "oferta").astype(float)
        return df.groupby("user_pseudo_id", observed=True).agg(
            num_compras=("product_type", "size"),
            gasto_usd=("usd_value", "sum"),
            compras_vip=("vip", "sum"),
            tasa_ofertas=("oferta", "mean"),
        ).reset_index()


class VariablesHistorial(BaseParquet):
    """Calcula aperturas y acumulados hasta la fecha de corte en ``historial_compras``."""

    COLUMNAS = [
        "user_pseudo_id", "table_date", "purchases_to_date", "vip_purchases_to_date",
        "ad_revenue_to_date", "total_revenue_to_date", "purchase_segment",
    ]

    def agrupar(self, inicio, fin):
        f_ini, f_fin = pd.Timestamp(inicio), pd.Timestamp(fin)
        df = self.cargar(None, f_fin).sort_values("table_date")
        if df.empty:
            return pd.DataFrame(columns=["user_pseudo_id"])

        abiertos = df[df["table_date"] >= f_ini].groupby("user_pseudo_id", observed=True)["table_date"].nunique()
        res = df.groupby("user_pseudo_id", observed=True).last().reset_index().drop(columns=["table_date"])
        res["dias_abiertos"] = res["user_pseudo_id"].map(abiertos).fillna(0).astype(int)
        return res


class VariablesUsuarios:
    """Une las 5 tablas a nivel de usuario para los modelos de fuga, clustering y VIP.

    :param carpeta_datos: Ruta a la carpeta con los Parquet limpios.
    :type carpeta_datos: str | Path
    """

    TABLAS = {
        "juego": ("minipuzzles_eventos_juego_limpio.parquet", VariablesJuego),
        "retos": ("minipuzzles_eventos_retos_limpio.parquet", VariablesRetos),
        "anuncios": ("minipuzzles_eventos_anuncios_limpio.parquet", VariablesAnuncios),
        "compra": ("minipuzzles_eventos_compra_limpio.parquet", VariablesCompras),
        "historial": ("minipuzzles_historial_compras_limpio.parquet", VariablesHistorial),
    }

    SEMANAS = [
        ("train_1", "2026-08-31", "2026-09-06", "2026-09-07", "2026-09-13"),
        ("train_2", "2026-09-07", "2026-09-13", "2026-09-14", "2026-09-20"),
        ("test", "2026-09-17", "2026-09-23", "2026-09-24", "2026-09-30"),
        ("prevision", "2026-09-24", "2026-09-30", None, None),
    ]

    def __init__(self, carpeta_datos="data/processed"):
        carpeta = Path(carpeta_datos)
        self.tablas = {}
        for nombre, (archivo, clase) in self.TABLAS.items():
            ruta = carpeta / archivo
            if nombre == "juego" or ruta.exists():
                self.tablas[nombre] = clase(ruta)

    def crear_periodo(self, inicio, fin, etq_ini=None, etq_fin=None, nombre_semana=None):
        """Agrupa un periodo de observacion y calcula la etiqueta ``fuga`` si se indican fechas."""
        f_ini, f_fin = pd.Timestamp(inicio), pd.Timestamp(fin)
        if etq_ini is not None and pd.Timestamp(etq_ini) <= f_fin:
            raise ErrorDatos("Las fechas de la etiqueta deben ir despues del periodo observado.")

        df = self.tablas["juego"].agrupar(f_ini, f_fin)
        if df.empty:
            return df

        for nombre in ("retos", "anuncios", "compra", "historial"):
            if nombre in self.tablas:
                extra = self.tablas[nombre].agrupar(f_ini, f_fin)
                if not extra.empty:
                    df = df.merge(extra, on="user_pseudo_id", how="left")

        # Si en juego salia Desconocido, miramos retos o compras para sacar el segmento
        seg = df["tipo_juego"].map(TIPOS_CLIENTE)
        if "tipo_retos" in df.columns:
            seg = seg.fillna(df["tipo_retos"].map(TIPOS_CLIENTE))
        tiene_vip = (df.get("compras_vip", 0).fillna(0) > 0) | (df.get("vip_purchases_to_date", 0).fillna(0) > 0)
        df["segmento_cliente"] = seg.mask(seg.isna() & tiene_vip, "VIP").fillna("Free")

        # Los conteos sin actividad pasan a 0; las medias quedan en NaN
        rellenar_cero = [
            "num_retos", "relojes_usados", "num_anuncios", "ingresos_anuncios",
            "num_compras", "gasto_usd", "compras_vip", "dias_abiertos",
            "purchases_to_date", "vip_purchases_to_date", "ad_revenue_to_date", "total_revenue_to_date",
        ]
        for col in rellenar_cero:
            df[col] = df[col].fillna(0) if col in df.columns else 0

        dias_periodo = int((f_fin - f_ini).days) + 1
        df["dias_en_periodo"] = (df["days_since_install"].fillna(dias_periodo) + 1).clip(1, dias_periodo)
        df["total_partidas"] = df["num_partidas"] + df["num_retos"]
        df["media_partidas_dia"] = df["total_partidas"] / df["dias_en_periodo"]
        df["peso_ult_3d"] = df["partidas_ult_3d"] / (df["num_partidas"] + 1.0)
        df["dias_abiertos_sin_jugar"] = (df["dias_abiertos"] - df["dias_jugados"]).clip(lower=0)
        df["juega_retos"] = (df["num_retos"] > 0).astype(int)
        df["ve_anuncios"] = (df["num_anuncios"] > 0).astype(int)
        df["ha_comprado"] = (df["num_compras"] > 0).astype(int)

        df = df.drop(columns=[c for c in ("tipo_juego", "tipo_retos", "purchase_segment") if c in df.columns])
        if nombre_semana is not None:
            df.insert(1, "semana", nombre_semana)

        if etq_ini is not None:
            activos = self.tablas["juego"].obtener_usuarios(etq_ini, etq_fin)
            if "retos" in self.tablas:
                activos |= self.tablas["retos"].obtener_usuarios(etq_ini, etq_fin)
            df["fuga"] = (~df["user_pseudo_id"].isin(activos)).astype(int)

        return df

    def generar_fuga(self, carpeta_salida="data/dataset modelos", guardar=True):
        """Crea ``train``, ``test`` y ``prevision`` con ventanas de 7 + 7 dias."""
        partes = {n: self.crear_periodo(i, f, ei, ef, n) for n, i, f, ei, ef in self.SEMANAS}
        datos = {
            "train": pd.concat([partes["train_1"], partes["train_2"]], ignore_index=True),
            "test": partes["test"],
            "prevision": partes["prevision"],
        }
        if guardar:
            salida = Path(carpeta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            for clave, tabla in datos.items():
                tabla.to_parquet(salida / f"dataset_fuga_{clave}.parquet", index=False)
        return datos

    def generar_clustering(self, carpeta_salida="data/dataset modelos", guardar=True):
        """Crea una tabla con una fila unica por jugador usando todo el mes."""
        df = self.crear_periodo("2026-08-31", "2026-09-30")
        if guardar:
            salida = Path(carpeta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            df.to_parquet(salida / "dataset_clustering.parquet", index=False)
        return df

    def generar_vip(self, carpeta_salida="data/dataset modelos", guardar=True, datos_fuga=None):
        """Filtra los usuarios Free y marca con ``pasa_a_vip`` si convierten en la semana siguiente."""
        if datos_fuga is None:
            bloques = {n: self.crear_periodo(i, f, nombre_semana=n) for n, i, f, _, _ in self.SEMANAS[:3]}
        else:
            tr = datos_fuga["train"].drop(columns=["fuga"], errors="ignore")
            bloques = {
                "train_1": tr[tr["semana"] == "train_1"],
                "train_2": tr[tr["semana"] == "train_2"],
                "test": datos_fuga["test"].drop(columns=["fuga"], errors="ignore"),
            }

        res_train = []
        res_test = None
        for nombre, _, _, ei, ef in self.SEMANAS[:3]:
            df = bloques[nombre]
            if df.empty:
                df = pd.DataFrame(columns=["user_pseudo_id", "semana", "pasa_a_vip"])
            else:
                df = df[df["segmento_cliente"] == "Free"].copy()
                j_sig = self.tablas["juego"].cargar(ei, ef, ["user_pseudo_id", "user_type"])
                nuevos_vip = set(j_sig[j_sig["user_type"].isin(["vip", "vip_consumibles"])]["user_pseudo_id"])
                if "compra" in self.tablas:
                    c_sig = self.tablas["compra"].cargar(ei, ef, ["user_pseudo_id", "product_type"])
                    nuevos_vip |= set(c_sig[c_sig["product_type"] == "vip"]["user_pseudo_id"])
                df["pasa_a_vip"] = df["user_pseudo_id"].isin(nuevos_vip).astype(int)

            if nombre.startswith("train"):
                res_train.append(df)
            else:
                res_test = df

        datos = {"train": pd.concat(res_train, ignore_index=True), "test": res_test}
        if guardar:
            salida = Path(carpeta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            for clave, tabla in datos.items():
                tabla.to_parquet(salida / f"dataset_vip_{clave}.parquet", index=False)
        return datos


if __name__ == "__main__":
    gen = VariablesUsuarios()
    fuga = gen.generar_fuga()
    clust = gen.generar_clustering()
    vip = gen.generar_vip(datos_fuga=fuga)
    print(f"Fuga -> train: {len(fuga['train'])}, test: {len(fuga['test'])}, prevision: {len(fuga['prevision'])}")
    print(f"Clustering -> {len(clust)} usuarios")
    print(f"VIP -> train: {len(vip['train'])}, test: {len(vip['test'])}")
