"""Cruce de módulos ENAHO 2025 (empleo, educación, salud) y filtro de Puno."""
import numpy as np
import pandas as pd

from carga_datos import (LLAVES, COLS_EMPLEO, COLS_EDUCACION, RAIZ,
                         leer_modulo)

PROCESSED = RAIZ / "data" / "processed"
COD_PUNO = "21"  # los dos primeros dígitos del UBIGEO identifican el departamento

# Módulo 04 (salud): P419A1..A4 y A8 = ¿quién aporta las cuotas del seguro?
# (1 = su centro de trabajo). Se usan EsSalud, seguro privado, EPS, FF.AA. y otro.
COLS_SEGURO = ["P419A1", "P419A2", "P419A3", "P419A4", "P419A8"]
COLS_SALUD = LLAVES + COLS_SEGURO

# Columnas que deben ser numéricas (vienen como texto, con espacios en blanco)
COLS_NUMERICAS = ["OCU500", "FAC500A", "P207", "P208A", "P301A", "P507",
                  "P510A1", "P510B", "P511A", "P512B", "P513T", "I524A1",
                  "P505R4", "P506R4", "P300A", "P301B", "ESTRATO", "DOMINIO"]


def a_numerico(serie):
    """Convierte texto a número; vacíos o espacios se vuelven NaN."""
    limpio = serie.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(limpio.replace("", np.nan), errors="coerce")


def cruzar_modulos():
    """Une empleo (05), educación (03) y salud (04) por persona."""
    empleo = leer_modulo("Enaho01a-2025-500.csv", COLS_EMPLEO)
    educ = leer_modulo("Enaho01A-2025-300.csv", COLS_EDUCACION)
    salud = leer_modulo("Enaho01A-2025-400.csv", COLS_SALUD)

    # Solo ocupados: son quienes tienen empleo que puede ser formal o informal
    empleo["OCU500"] = a_numerico(empleo["OCU500"])
    ocupados = empleo[empleo["OCU500"] == 1].copy()

    df = ocupados.merge(educ, on=LLAVES, how="left", validate="one_to_one")
    df = df.merge(salud, on=LLAVES, how="left", validate="one_to_one",
                  indicator="_en_salud")
    sin_salud = int((df["_en_salud"] == "left_only").sum())
    df = df.drop(columns="_en_salud")

    # 1 si algún seguro de salud lo paga su centro de trabajo (respuesta = 1)
    seguro = pd.concat([a_numerico(df[c]) for c in COLS_SEGURO], axis=1)
    df["seguro_empleador"] = (seguro == 1).any(axis=1).astype(int)
    df = df.drop(columns=COLS_SEGURO)
    return df, len(ocupados), sin_salud


def filtrar_puno(df):
    """Deja solo el departamento de Puno (UBIGEO empieza con 21)."""
    ubigeo = df["UBIGEO"].astype(str).str.strip().str.zfill(6)
    return df[ubigeo.str[:2] == COD_PUNO].copy()


if __name__ == "__main__":
    df, n_ocupados, sin_salud = cruzar_modulos()
    print(f"Ocupados a nivel nacional: {n_ocupados}")
    print(f"Filas tras el cruce:       {len(df)}")
    print(f"Sin datos de educación:    {df['P300A'].isna().sum()}")
    print(f"Sin registro de salud:     {sin_salud}")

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