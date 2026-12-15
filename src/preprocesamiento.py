"""Selección de variables predictoras, partición train/test y preprocesamiento."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from limpieza import PROCESSED

ENTRADA = PROCESSED / "ocupados_puno_etiquetado.csv"
SEMILLA = 42
OBJETIVOS = ["informal", "informal_seguro"]

# Variables que NO pueden ser predictoras (evita fuga de información)
EXCLUIDAS = {
    "P507": "define la etiqueta (categoría ocupacional)",
    "P510A1": "define la etiqueta (registro SUNAT)",
    "P510B": "define la etiqueta (libros de cuentas)",
    "P511A": "define la etiqueta principal (contrato)",
    "seguro_empleador": "define la etiqueta alternativa (seguro de salud)",
    "I524A1": "solo existe para asalariados (70% vacío): delata la categoría",
    "P301B": "año dentro del nivel, no son años de estudio; 7% vacío",
}
# Columnas originales de las que se construyen las predictoras
ORIGEN = ["P207", "P208A", "P513T", "P512B", "P301A", "P300A", "ESTRATO",
          "P505R4", "P506R4"]
assert not set(ORIGEN) & set(EXCLUIDAS), "Una variable excluida entró como predictora"

NUMERICAS = ["edad", "horas_trabajo", "log_tamano_centro", "nivel_educativo"]
CATEGORICAS = ["sexo", "lengua_materna", "estrato", "ocupacion_grupo", "sector"]

# Divisiones CIIU Rev.4 (2 primeros dígitos de P506R4) agrupadas en sectores
CORTES_SECTOR = [0, 9, 33, 43, 47, 53, 56, 82, 88, 99]
ETIQUETAS_SECTOR = ["agro_pesca_mineria", "manufactura", "construccion_agua_energia",
                    "comercio", "transporte", "alojamiento_comida",
                    "servicios_empresariales", "admin_publica_educ_salud",
                    "otros_servicios"]


def crear_variables(df):
    """Construye la matriz de predictoras a partir de las columnas ENAHO."""
    X = pd.DataFrame(index=df.index)
    X["edad"] = df["P208A"]
    X["horas_trabajo"] = df["P513T"]
    # En P512B, 9998 y 9999 significan "no sabe": se convierten en vacío
    tamano = df["P512B"].where(df["P512B"] < 9990)
    X["log_tamano_centro"] = np.log1p(tamano)
    X["nivel_educativo"] = df["P301A"]
    X["sexo"] = df["P207"].map({1: "hombre", 2: "mujer"})
    X["lengua_materna"] = (df["P300A"].map({1: "quechua", 2: "aimara", 4: "castellano"})
                           .fillna("otra"))
    X["estrato"] = df["ESTRATO"].astype(int).astype(str)
    # Grupo ocupacional CNO-2015: primer dígito del código de 4 dígitos
    X["ocupacion_grupo"] = (df["P505R4"].where(df["P505R4"] < 9990) // 1000
                            ).astype("Int64").astype(str)
    division = df["P506R4"].where(df["P506R4"] < 9990) // 100
    X["sector"] = pd.cut(division, CORTES_SECTOR,
                         labels=ETIQUETAS_SECTOR).astype(object)
    return X


def construir_preprocesador(escalar=False):
    """Imputa vacíos, codifica categorías y (opcional) escala las numéricas.

    escalar=True para modelos sensibles a la escala (regresión logística);
    los árboles y ensambles no lo necesitan.
    """
    pasos_num = [("imputar", SimpleImputer(strategy="median", add_indicator=True))]
    if escalar:
        pasos_num.append(("escalar", StandardScaler()))
    categorico = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="desconocido")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=0.01, sparse_output=False)),
    ])
    pre = ColumnTransformer([("num", Pipeline(pasos_num), NUMERICAS),
                             ("cat", categorico, CATEGORICAS)],
                            verbose_feature_names_out=False)
    return pre.set_output(transform="pandas")


def preparar_datos():
    """Devuelve X, Y (las dos etiquetas) y los índices de train y test (80/20)."""
    df = pd.read_csv(ENTRADA)
    X = crear_variables(df)
    Y = df[OBJETIVOS]
    # Se estratifica por ambas etiquetas a la vez. El grupo (informal=1,
    # informal_seguro=0) tiene solo 2 casos y se une al (1,1) para poder estratificar.
    grupo = Y["informal"].astype(str) + Y["informal_seguro"].astype(str)
    grupo = grupo.replace({"10": "11"})
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.2, stratify=grupo, random_state=SEMILLA)
    return X, Y, idx_train, idx_test


if __name__ == "__main__":
    X, Y, idx_train, idx_test = preparar_datos()
    print("Variables excluidas como predictoras:")
    for v, motivo in EXCLUIDAS.items():
        print(f"  {v:17s} {motivo}")

    print(f"\nPredictoras: {list(X.columns)}")
    print(f"Train: {len(idx_train)}  |  Test: {len(idx_test)}")
    for obj in OBJETIVOS:
        print(f"\n{obj}: formales en train={int((Y.loc[idx_train, obj] == 0).sum())}"
              f" ({1 - Y.loc[idx_train, obj].mean():.1%}), "
              f"en test={int((Y.loc[idx_test, obj] == 0).sum())}"
              f" ({1 - Y.loc[idx_test, obj].mean():.1%})")

    for escalar in (False, True):
        pre = construir_preprocesador(escalar)
        Xt_train = pre.fit_transform(X.loc[idx_train])   # se ajusta SOLO con train
        Xt_test = pre.transform(X.loc[idx_test])
        print(f"\nescalar={escalar}: matriz train {Xt_train.shape}, test {Xt_test.shape}, "
              f"vacíos tras transformar: {int(Xt_train.isna().sum().sum() + Xt_test.isna().sum().sum())}")
    print("\nColumnas finales:", list(Xt_train.columns))