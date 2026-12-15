"""Cruce de módulos ENAHO 2025 y filtro de ocupados de Puno."""
from pathlib import Path
import numpy as np
import pandas as pd

from carga_datos import (LLAVES, COLS_EMPLEO, COLS_EDUCACION, RAIZ,
                         leer_modulo)

PROCESSED = RAIZ / "data" / "processed"
COD_PUNO = "21"  # los dos primeros dígitos del UBIGEO identifican el departamento

# Columnas que deben ser numéricas (vienen como texto, con espacios en blanco)
COLS_NUMERICAS = ["OCU500", "FAC500A", "P207", "P208A", "P301A", "P507",
                  "P510A1", "P510B", "P511A", "P512B", "P513T", "I524A1",
                  "P505R4", "P506R4", "P300A", "P301B", "ESTRATO", "DOMINIO"]


def a_numerico(serie):
    """Convierte texto a número; vacíos o espacios se vuelven NaN."""
    limpio = serie.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(limpio.replace("", np.nan), errors="coerce")


def cruzar_modulos():
    """Une empleo (módulo 05) con educación (módulo 03) por persona."""
    empleo = leer_modulo("Enaho01a-2025-500.csv", COLS_EMPLEO)
    educ = leer_modulo("Enaho01A-2025-300.csv", COLS_EDUCACION)

    # Solo ocupados: son quienes tienen empleo que puede ser formal o informal
    empleo["OCU500"] = a_numerico(empleo["OCU500"])
    ocupados = empleo[empleo["OCU500"] == 1].copy()

    df = ocupados.merge(educ, on=LLAVES, how="left", validate="one_to_one")
    return df, len(ocupados)


def filtrar_puno(df):
    """Deja solo el departamento de Puno (UBIGEO empieza con 21)."""
    ubigeo = df["UBIGEO"].astype(str).str.strip().str.zfill(6)
    return df[ubigeo.str[:2] == COD_PUNO].copy()


if __name__ == "__main__":
    df, n_ocupados = cruzar_modulos()
    print(f"Ocupados a nivel nacional: {n_ocupados}")
    print(f"Filas tras el cruce:       {len(df)}")
    print(f"Sin datos de educación:    {df['P300A'].isna().sum()}")

    puno = filtrar_puno(df)
    for c in COLS_NUMERICAS:
        if c in puno.columns:
            puno[c] = a_numerico(puno[c])
    print(f"Ocupados en Puno:          {len(puno)}")
    print("\nValores faltantes (%):")
    print((puno.isna().mean() * 100).round(1).sort_values(ascending=False).head(8))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    salida = PROCESSED / "ocupados_puno.csv"
    puno.to_csv(salida, index=False, encoding="utf-8")
    print(f"\nGuardado en: {salida}")