"""Modelos base: referencia mínima y modelos simples para comparar con los ensambles."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from carga_datos import RAIZ
from evaluacion import SEMILLA, evaluar_cv, resumir
from preprocesamiento import OBJETIVOS, construir_preprocesador, preparar_datos

REPORTES = RAIZ / "reports"


def modelos_base():
    """Diccionario nombre -> Pipeline (preprocesamiento + modelo)."""
    return {
        "Referencia (todos informales)": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", DummyClassifier(strategy="prior"))]),
        "Regresion logistica": Pipeline([
            ("pre", construir_preprocesador(escalar=True)),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=2000))]),
        "Arbol poco profundo": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", DecisionTreeClassifier(max_depth=4, min_samples_leaf=10,
                                              class_weight="balanced",
                                              random_state=SEMILLA))]),
        "Arbol profundo": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", DecisionTreeClassifier(class_weight="balanced",
                                              random_state=SEMILLA))]),
    }


if __name__ == "__main__":
    X, Y, idx_train, idx_test = preparar_datos()
    Xtr = X.loc[idx_train]          # el test NO se toca hasta el final

    todos = []
    for objetivo in OBJETIVOS:
        ytr = Y.loc[idx_train, objetivo]
        for nombre, modelo in modelos_base().items():
            folds = evaluar_cv(modelo, Xtr, ytr)
            folds.insert(0, "modelo", nombre)
            folds.insert(0, "objetivo", objetivo)
            todos.append(folds)
            print(f"[{objetivo}] {nombre}: listo ({len(folds)} pliegues)")

    folds = pd.concat(todos, ignore_index=True)
    resumen = (folds.groupby(["objetivo", "modelo"], sort=False)
                    .agg(["mean", "std"]).round(3))
    REPORTES.mkdir(exist_ok=True)
    folds.to_csv(REPORTES / "cv_base_pliegues.csv", index=False)
    resumen.to_csv(REPORTES / "cv_base_resumen.csv")

    medias = folds.groupby(["objetivo", "modelo"], sort=False).mean().round(3)
    print("\nMedia de las métricas en validación cruzada (5x5 pliegues):")
    print(medias.to_string())