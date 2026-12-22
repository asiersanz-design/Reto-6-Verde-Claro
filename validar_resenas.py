import pandas as pd

df = pd.read_csv("data/resenas_puzztime_completo.csv", dtype=str)

print("Total de reseñas:", len(df))

print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\nReseñas con algún campo ausente:")
print(df.isnull().any(axis=1).sum())

# Validar las valoraciones
valoraciones = pd.to_numeric(df["valoracion"], errors="coerce")

print("\nValoraciones incorrectas:")
print((~valoraciones.isin([1, 2, 3, 4, 5])).sum())

# Validar las fechas
fechas_envio = pd.to_datetime(df["fecha_envio"], errors="coerce", utc=True)
fechas_actualizacion = pd.to_datetime(df["fecha_actualizacion"], errors="coerce", utc=True)

print("\nFechas de envío incorrectas:", fechas_envio.isna().sum())
print("Fechas de actualización incorrectas:", fechas_actualizacion.isna().sum())

# Comprobar que la actualización no sea anterior al envío
print("\nFechas incoherentes:")
print((fechas_actualizacion < fechas_envio).sum())

# Comprobar identificadores duplicados
print("\nReseñas duplicadas:")
print(df.duplicated(subset=["id_resena"]).sum())

# Comprobar la cobertura
total_esperado = 20719

print("\nReseñas no recuperadas:", total_esperado - len(df))
print("Cobertura:", round(len(df) / total_esperado * 100, 2), "%")

incoherentes = df[fechas_actualizacion < fechas_envio]

print("\nEjemplos de fechas incoherentes:")
print(incoherentes[["id_resena", "fecha_envio", "fecha_actualizacion"]].head(10).to_string(index=False))

diferencia = (fechas_envio - fechas_actualizacion).dt.total_seconds()

print("\nDiferencia en segundos de las fechas incoherentes:")
print(diferencia[diferencia > 0].value_counts())

df["fecha_incoherente"] = fechas_actualizacion < fechas_envio

print("\nReseñas marcadas como incoherentes:")
print(df["fecha_incoherente"].value_counts())

df["valoracion"] = valoraciones.astype(int)
df["fecha_envio"] = fechas_envio
df["fecha_actualizacion"] = fechas_actualizacion

df.to_csv("data/resenas_puzztime_validadas.csv", index=False, encoding="utf-8-sig")

print("Datos validados guardados correctamente.")