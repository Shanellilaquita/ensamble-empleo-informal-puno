"""Lectura de los módulos 03 (educación) y 05 (empleo) de la ENAHO 2025."""
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
LLAVES = ["CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO"]

COLS_EMPLEO = LLAVES + [
    "UBIGEO", "DOMINIO", "ESTRATO", "OCU500", "FAC500A",
    "P207", "P208A", "P301A",              # sexo, edad, nivel educativo
    "P507", "P510A1", "P510B", "P511A",    # variables para construir la etiqueta
    "P512B", "P513T", "I524A1",            # tamaño del centro, horas, ingreso
    "P505R4", "P506R4",                    # ocupación (CIUO) y rama (CIIU)
]
COLS_EDUCACION = LLAVES + ["P300A", "P301B"]  # lengua materna, años de estudio


def leer_modulo(nombre_archivo, columnas):
    """Lee un CSV de la ENAHO (separador ';', codificación latin-1)."""
    df = pd.read_csv(RAW / nombre_archivo, sep=";", encoding="latin-1",
                     usecols=columnas, low_memory=False)
    for c in LLAVES:
        df[c] = df[c].astype(str).str.strip()
    return df


if __name__ == "__main__":
    empleo = leer_modulo("Enaho01a-2025-500.csv", COLS_EMPLEO)
    educ = leer_modulo("Enaho01A-2025-300.csv", COLS_EDUCACION)
    print("Empleo:", empleo.shape)
    print("Educación:", educ.shape)
    print(empleo["OCU500"].value_counts())