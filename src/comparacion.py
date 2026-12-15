"""Comparación final: validación cruzada, diferencias pareadas y prueba en test."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             recall_score, roc_auc_score, roc_curve)

from carga_datos import RAIZ
from evaluacion import N_PLIEGUES, SEMILLA
from modelos_base import modelos_base
from modelos_ensamble import modelos_ensamble
from preprocesamiento import OBJETIVOS, preparar_datos

REPORTES = RAIZ / "reports"
FIGURAS = REPORTES / "figures"
METRICAS = ["roc_auc", "pr_auc_formal", "f1_formal", "recall_formal", "precision_formal"]
ENSAMBLES = ["Bagging de arboles", "Random Forest", "Gradient Boosting", "XGBoost",
             "Voting (promedio)", "Stacking"]
REFERENCIAS = ["Regresion logistica", "Arbol profundo"]
GRIS, ROJO = "#8a8a8a", "#c8553d"


def cargar_cv():
    base = pd.read_csv(REPORTES / "cv_base_pliegues.csv")
    ens = pd.read_csv(REPORTES / "cv_ensamble_pliegues.csv")
    return pd.concat([base, ens], ignore_index=True)


def tabla_resumen(folds):
    g = folds.groupby(["objetivo", "modelo"], sort=False)[METRICAS]
    return g.mean().round(3).join(g.std().round(3), rsuffix="_sd")


def holm(p):
    """Ajuste de Holm para comparaciones múltiples."""
    p = np.asarray(p)
    orden = np.argsort(p)
    ajustado = np.empty_like(p)
    maximo = 0.0
    for rango, i in enumerate(orden):
        maximo = max(maximo, (len(p) - rango) * p[i])
        ajustado[i] = min(1.0, maximo)
    return ajustado


def comparar_pareado(folds, referencia, metrica):
    """Diferencia (ensamble - referencia) en los mismos 25 pliegues.

    Prueba t remuestreada corregida de Nadeau y Bengio: los pliegues comparten
    datos de entrenamiento, así que la varianza se infla por (1/k + n_test/n_train).
    """
    filas = []
    k = N_PLIEGUES * 5
    factor = 1 / k + (1 / N_PLIEGUES) / (1 - 1 / N_PLIEGUES)
    for objetivo in OBJETIVOS:
        sub = folds[folds["objetivo"] == objetivo]
        ref = sub[sub["modelo"] == referencia][metrica].to_numpy()
        for modelo in ENSAMBLES:
            d = sub[sub["modelo"] == modelo][metrica].to_numpy() - ref
            error = np.sqrt(factor * d.var(ddof=1))
            t = d.mean() / error if error > 0 else 0.0
            p = 2 * stats.t.sf(abs(t), df=k - 1)
            tc = stats.t.ppf(0.975, df=k - 1)
            filas.append({"objetivo": objetivo, "metrica": metrica,
                          "referencia": referencia, "modelo": modelo,
                          "diferencia": d.mean(), "ic95_inf": d.mean() - tc * error,
                          "ic95_sup": d.mean() + tc * error, "p": p})
    tabla = pd.DataFrame(filas)
    tabla["p_holm"] = np.nan
    for objetivo in OBJETIVOS:           # Holm dentro de cada familia de 6 pruebas
        m = tabla["objetivo"] == objetivo
        tabla.loc[m, "p_holm"] = holm(tabla.loc[m, "p"].to_numpy())
    return tabla


def fig_cv(folds):
    modelos = [m for m in folds["modelo"].unique() if not m.startswith("Referencia")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for fila, (metrica, titulo) in enumerate([("roc_auc", "ROC-AUC"),
                                              ("pr_auc_formal", "PR-AUC (clase formal)")]):
        for col, objetivo in enumerate(OBJETIVOS):
            ax = axes[fila, col]
            sub = folds[folds["objetivo"] == objetivo]
            y = np.arange(len(modelos))[::-1]
            medias = [sub[sub.modelo == m][metrica].mean() for m in modelos]
            sds = [sub[sub.modelo == m][metrica].std() for m in modelos]
            colores = [ROJO if m in ENSAMBLES else GRIS for m in modelos]
            ax.errorbar(medias, y, xerr=sds, fmt="none", ecolor="#555", capsize=3, lw=1)
            ax.scatter(medias, y, c=colores, s=55, zorder=3)
            ax.set_yticks(y, modelos)
            ax.set_title(f"{titulo} - {objetivo}")
            ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Validación cruzada 5x5 (punto = media, barra = desv. estándar; "
                 "rojo = ensambles, gris = modelos base)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURAS / "04_comparacion_validacion_cruzada.png", dpi=150)
    plt.close(fig)


def bootstrap_ic(y, p, funcion, n=1000):
    """IC 95% por remuestreo del conjunto de prueba."""
    rng = np.random.default_rng(SEMILLA)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(funcion(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def evaluar_test():
    """Ajusta cada modelo con TODO el train y lo evalúa UNA vez en el test."""
    X, Y, idx_train, idx_test = preparar_datos()
    Xtr, Xte = X.loc[idx_train], X.loc[idx_test]
    filas, curvas = [], {}
    for objetivo in OBJETIVOS:
        ytr, yte = Y.loc[idx_train, objetivo], Y.loc[idx_test, objetivo].to_numpy()
        peso = (ytr == 0).sum() / (ytr == 1).sum()
        modelos = {**modelos_base(), **modelos_ensamble(peso)}
        for nombre, modelo in modelos.items():
            if nombre.startswith("Referencia"):
                continue
            modelo.fit(Xtr, ytr)
            p = modelo.predict_proba(Xte)[:, 1]            # prob. de informal
            ap = lambda y, p: average_precision_score(1 - y, 1 - p)
            ic_roc = bootstrap_ic(yte, p, roc_auc_score)
            ic_pr = bootstrap_ic(yte, p, ap)
            pred = (p >= 0.5).astype(int)
            filas.append({"objetivo": objetivo, "modelo": nombre,
                          "roc_auc": roc_auc_score(yte, p),
                          "roc_auc_ic_inf": ic_roc[0], "roc_auc_ic_sup": ic_roc[1],
                          "pr_auc_formal": ap(yte, p),
                          "pr_auc_ic_inf": ic_pr[0], "pr_auc_ic_sup": ic_pr[1],
                          "f1_formal": f1_score(yte, pred, pos_label=0),
                          "recall_formal": recall_score(yte, pred, pos_label=0)})
            curvas[(objetivo, nombre)] = (yte, p)
    return pd.DataFrame(filas), curvas


def fig_curvas(curvas):
    elegidos = ["Regresion logistica", "Arbol profundo", "Random Forest",
                "XGBoost", "Voting (promedio)"]
    colores = dict(zip(elegidos, ["#222", GRIS, "#3d6b8c", "#c8553d", "#5b8c3d"]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for fila, objetivo in enumerate(OBJETIVOS):
        for nombre in elegidos:
            y, p = curvas[(objetivo, nombre)]
            fpr, tpr, _ = roc_curve(y, p)
            axes[fila, 0].plot(fpr, tpr, color=colores[nombre], label=nombre, lw=1.6)
            prec, rec, _ = precision_recall_curve(1 - y, 1 - p)
            axes[fila, 1].plot(rec, prec, color=colores[nombre], lw=1.6)
        axes[fila, 0].plot([0, 1], [0, 1], ":", color="#aaa")
        axes[fila, 0].set(title=f"Curva ROC (test) - {objetivo}",
                          xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
        axes[fila, 1].set(title=f"Precisión-recall, clase formal (test) - {objetivo}",
                          xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02))
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURAS / "05_curvas_conjunto_prueba.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIGURAS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    folds = cargar_cv()
    resumen = tabla_resumen(folds)
    resumen.to_csv(REPORTES / "comparacion_cv.csv")
    print("=== Validación cruzada (media; la desviación está en el CSV) ===")
    print(resumen[METRICAS].to_string())
    fig_cv(folds)

    pareado = pd.concat([comparar_pareado(folds, r, m)
                         for r in REFERENCIAS for m in ["roc_auc", "pr_auc_formal"]],
                        ignore_index=True)
    pareado.to_csv(REPORTES / "comparacion_pareada.csv", index=False)
    vs_log = pareado[pareado["referencia"] == "Regresion logistica"]
    print("\n=== Diferencia contra la REGRESIÓN LOGÍSTICA (IC 95% corregido, p de Holm) ===")
    print(vs_log[["objetivo", "metrica", "modelo", "diferencia", "ic95_inf",
                  "ic95_sup", "p_holm"]].round(3).to_string(index=False))
    vs_arb = pareado[pareado["referencia"] == "Arbol profundo"]
    print("\n=== Diferencia contra el ÁRBOL PROFUNDO ===")
    print(vs_arb[["objetivo", "metrica", "modelo", "diferencia", "ic95_inf",
                  "ic95_sup", "p_holm"]].round(3).to_string(index=False))

    test, curvas = evaluar_test()
    test.round(3).to_csv(REPORTES / "resultados_conjunto_prueba.csv", index=False)
    print("\n=== Conjunto de prueba (343 casos; se evalúa UNA sola vez) ===")
    print(test.round(3).to_string(index=False))
    fig_curvas(curvas)
    print(f"\nFiguras y tablas guardadas en: {REPORTES}")