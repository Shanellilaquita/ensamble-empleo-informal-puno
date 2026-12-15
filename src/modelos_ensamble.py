"""Modelos de ensamble: bagging, boosting y combinación de modelos (stacking/voting)."""
import time

import pandas as pd
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from carga_datos import RAIZ
from evaluacion import SEMILLA, evaluar_cv
from preprocesamiento import OBJETIVOS, construir_preprocesador, preparar_datos

REPORTES = RAIZ / "reports"


def _logistica():
    return Pipeline([("pre", construir_preprocesador(escalar=True)),
                     ("modelo", LogisticRegression(class_weight="balanced",
                                                   max_iter=2000))])


def _random_forest(n_arboles=200):
    return Pipeline([("pre", construir_preprocesador()),
                     ("modelo", RandomForestClassifier(
                         n_estimators=n_arboles, min_samples_leaf=3,
                         class_weight="balanced_subsample",
                         random_state=SEMILLA, n_jobs=-1))])


def _xgboost(peso_formal):
    # scale_pos_weight < 1 le da más peso a la clase formal (informal = 0)
    return Pipeline([("pre", construir_preprocesador()),
                     ("modelo", XGBClassifier(
                         n_estimators=300, learning_rate=0.05, max_depth=3,
                         subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=peso_formal,
                         random_state=SEMILLA, n_jobs=2))])


def modelos_ensamble(peso_formal):
    """Diccionario nombre -> Pipeline.

    peso_formal = (#formales / #informales) del conjunto de entrenamiento; solo
    usa la proporción de clases, no las predictoras.
    """
    return {
        "Bagging de arboles": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", BaggingClassifier(
                DecisionTreeClassifier(class_weight="balanced"),
                n_estimators=100, random_state=SEMILLA, n_jobs=-1))]),
        "Random Forest": _random_forest(),
        "Gradient Boosting": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, max_depth=3,
                class_weight="balanced", random_state=SEMILLA))]),
        "XGBoost": _xgboost(peso_formal),
        # En Voting y Stacking el Random Forest es más ligero (100 árboles) para
        # que la validación cruzada no se alargue demasiado
        "Voting (promedio)": VotingClassifier(
            [("lr", _logistica()), ("rf", _random_forest(100)),
             ("xgb", _xgboost(peso_formal))], voting="soft"),
        "Stacking": StackingClassifier(
            [("lr", _logistica()), ("rf", _random_forest(100)),
             ("xgb", _xgboost(peso_formal))],
            final_estimator=LogisticRegression(class_weight="balanced"),
            stack_method="predict_proba", cv=3),
    }


if __name__ == "__main__":
    X, Y, idx_train, idx_test = preparar_datos()
    Xtr = X.loc[idx_train]          # el test NO se toca hasta el final

    todos = []
    for objetivo in OBJETIVOS:
        ytr = Y.loc[idx_train, objetivo]
        peso_formal = (ytr == 0).sum() / (ytr == 1).sum()
        for nombre, modelo in modelos_ensamble(peso_formal).items():
            t0 = time.time()
            folds = evaluar_cv(modelo, Xtr, ytr)
            folds.insert(0, "modelo", nombre)
            folds.insert(0, "objetivo", objetivo)
            todos.append(folds)
            print(f"[{objetivo}] {nombre}: listo en {time.time() - t0:.0f} s", flush=True)

    folds = pd.concat(todos, ignore_index=True)
    REPORTES.mkdir(exist_ok=True)
    folds.to_csv(REPORTES / "cv_ensamble_pliegues.csv", index=False)

    medias = folds.groupby(["objetivo", "modelo"], sort=False).mean().round(3)
    medias.to_csv(REPORTES / "cv_ensamble_resumen.csv")
    print("\nMedia de las métricas en validación cruzada (5x5 pliegues):")
    print(medias.to_string())