"""Construcción de la variable objetivo `informal` (proxy del empleo informal)."""
import numpy as np
import pandas as pd

from limpieza import PROCESSED

ENTRADA = PROCESSED / "ocupados_puno.csv"
SALIDA = PROCESSED / "ocupados_puno_etiquetado.csv"


def _por_cuenta_propia_informal(df):
    """Empleadores e independientes cuyo negocio no está registrado en SUNAT
    (P510A1 = 3) o que, siendo persona natural, no llevan libros (P510B = 2)."""
    return df["P507"].isin([1, 2]) & (
        (df["P510A1"] == 3) | ((df["P510B"] == 2) & (df["P510A1"] != 1)))


def construir_informal(df):
    """Etiqueta PRINCIPAL (1 = informal, 0 = formal), basada en el contrato.

    - Empleadores e independientes: ver `_por_cuenta_propia_informal`.
    - Trabajadores familiares no remunerados (P507 = 5) y del hogar (6): informales.
    - Empleados, obreros y otros (P507 = 3, 4, 7): informales si no tienen
      contrato (P511A = 7) o si trabajan en un negocio sin RUC (P510A1 = 3).
    """
    sin_remuneracion = df["P507"].isin([5, 6])
    dependiente = df["P507"].isin([3, 4, 7]) & (
        (df["P511A"] == 7) | (df["P510A1"] == 3))
    return (_por_cuenta_propia_informal(df) | sin_remuneracion
            | dependiente).astype(int)


def construir_informal_seguro(df):
    """Etiqueta ALTERNATIVA, más cercana a la definición del INEI: los
    asalariados (P507 = 3, 4, 6, 7) son informales si ningún seguro de salud
    lo paga su centro de trabajo. Independientes y familiares no remunerados
    se tratan igual que en la etiqueta principal."""
    asalariado = df["P507"].isin([3, 4, 6, 7])
    return (_por_cuenta_propia_informal(df) | df["P507"].eq(5)
            | (asalariado & (df["seguro_empleador"] == 0))).astype(int)


def resumen(df, col):
    pond = np.average(df[col], weights=df["FAC500A"])
    return (f"{col}: informales={int(df[col].sum())}, formales={int((df[col] == 0).sum())}, "
            f"tasa sin ponderar={df[col].mean():.1%}, ponderada={pond:.1%}")


if __name__ == "__main__":
    df = pd.read_csv(ENTRADA)
    df["informal"] = construir_informal(df)
    df["informal_seguro"] = construir_informal_seguro(df)

    print(f"Observaciones: {len(df)}\n")
    print(resumen(df, "informal"))
    print(resumen(df, "informal_seguro"))
    print("\nConcordancia entre ambas etiquetas (filas = principal):")
    print(pd.crosstab(df["informal"], df["informal_seguro"]))
    print("\nTasa de informalidad por categoría ocupacional (P507):")
    print(df.groupby("P507")[["informal", "informal_seguro"]].mean().round(3))

    df.to_csv(SALIDA, index=False, encoding="utf-8")
    print(f"\nGuardado en: {SALIDA}")