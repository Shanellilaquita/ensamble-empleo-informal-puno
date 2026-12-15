"""Evaluación común a todos los modelos: validación cruzada estratificada repetida.

Todos los modelos (base y ensambles) se evalúan con EXACTAMENTE los mismos
pliegues (misma semilla), de modo que la comparación sea justa.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

SEMILLA = 42
N_PLIEGUES = 5
N_REPETICIONES = 5


def _pr_auc_formal(y_true, p_informal):
    """Área bajo la curva precisión-recall de la clase FORMAL (la minoritaria)."""
    return average_precision_score(1 - np.asarray(y_true), 1 - np.asarray(p_informal))


# La clase minoritaria es "formal" (informal = 0), por eso pos_label=0
SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc_formal": make_scorer(_pr_auc_formal, response_method="predict_proba"),
    "balanced_acc": "balanced_accuracy",
    "f1_formal": make_scorer(f1_score, pos_label=0),
    "recall_formal": make_scorer(recall_score, pos_label=0),
    "precision_formal": make_scorer(precision_score, pos_label=0, zero_division=0),
    "accuracy": "accuracy",
}


def evaluar_cv(modelo, X, y):
    """Devuelve una fila por pliegue con todas las métricas (25 filas)."""
    cv = RepeatedStratifiedKFold(n_splits=N_PLIEGUES, n_repeats=N_REPETICIONES,
                                 random_state=SEMILLA)
    res = cross_validate(modelo, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return pd.DataFrame({k.replace("test_", ""): v for k, v in res.items()
                         if k.startswith("test_")})


def resumir(folds):
    """Media y desviación estándar de cada métrica entre los pliegues."""
    return folds.agg(["mean", "std"]).T