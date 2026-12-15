"""Análisis exploratorio: tasas de informalidad por grupo y gráficos."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas
import matplotlib.pyplot as plt

from carga_datos import RAIZ
from limpieza import PROCESSED

FIGURAS = RAIZ / "reports" / "figures"
ENTRADA = PROCESSED / "ocupados_puno_etiquetado.csv"
COLOR = {"informal": "#c8553d", "informal_seguro": "#3d6b8c"}
NOMBRE = {"informal": "Etiqueta principal (contrato)",
          "informal_seguro": "Etiqueta alternativa (seguro)"}


def preparar(df):
    """Crea variables agrupadas legibles para el análisis exploratorio."""
    d = df.copy()
    d["sexo"] = d["P207"].map({1: "Hombre", 2: "Mujer"})
    d["area"] = np.where(d["ESTRATO"] <= 5, "Urbana", "Rural")  # estratos 1-5 urbanos
    d["edad_grupo"] = pd.cut(d["P208A"], [13, 24, 34, 44, 59, 120],
                             labels=["14-24", "25-34", "35-44", "45-59", "60+"])
    d["educacion"] = pd.cut(d["P301A"], [0, 3, 5, 6, 8, 11], labels=[
        "Sin nivel/prim.\nincompleta", "Prim. completa/\nsec. incompleta",
        "Secundaria\ncompleta", "Superior no\nuniversitaria", "Superior\nuniversitaria"])
    d["lengua"] = d["P300A"].map({1: "Quechua", 2: "Aimara", 4: "Castellano"}) \
                            .fillna("Otra")
    # En P512B, 9998 y 9999 son códigos de "no sabe"/sin dato, no cantidades
    p512 = d["P512B"].where(d["P512B"] < 9990)
    d["tamano"] = pd.cut(p512, [0, 1, 5, 10, 50, 1e6],
                         labels=["1 persona", "2-5", "6-10", "11-50", "51+"])
    return d


def tabla_tasas(d, variables):
    """Tasas de informalidad por grupo (sin ponderar y ponderada)."""
    filas = []
    for v in variables:
        for grupo, g in d.groupby(v, observed=True):
            fila = {"variable": v, "grupo": str(grupo).replace("\n", " "), "n": len(g)}
            for col in COLOR:
                fila[f"{col}_sin_pond"] = g[col].mean()
                fila[f"{col}_pond"] = np.average(g[col], weights=g["FAC500A"])
            filas.append(fila)
    return pd.DataFrame(filas)


def fig_distribucion(d):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(2)
    for i, col in enumerate(COLOR):
        cuentas = [int((d[col] == 1).sum()), int((d[col] == 0).sum())]
        b = ax.bar(x + (i - 0.5) * 0.38, cuentas, 0.38, color=COLOR[col],
                   label=NOMBRE[col])
        ax.bar_label(b, padding=2, fontsize=9)
    ax.set_xticks(x, ["Informal", "Formal"])
    ax.set_ylabel("Trabajadores ocupados (muestra)")
    ax.set_title("Distribución de la variable objetivo (Puno, ENAHO 2025)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURAS / "01_distribucion_variable_objetivo.png", dpi=150)
    plt.close(fig)


def fig_tasas(d):
    variables = [("sexo", "Sexo"), ("area", "Área de residencia"),
                 ("edad_grupo", "Grupo de edad"), ("educacion", "Nivel educativo"),
                 ("lengua", "Lengua materna"), ("tamano", "Tamaño del centro de trabajo")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, (v, titulo) in zip(axes.ravel(), variables):
        # se omiten grupos con menos de 10 casos: sus tasas no son confiables
        grupos = [(g, sub) for g, sub in d.groupby(v, observed=True) if len(sub) >= 10]
        x = np.arange(len(grupos))
        for i, col in enumerate(COLOR):
            tasas = [sub[col].mean() for _, sub in grupos]
            ax.bar(x + (i - 0.5) * 0.38, tasas, 0.38, color=COLOR[col],
                   label=NOMBRE[col] if v == "sexo" else None)
        ax.set_xticks(x, [f"{g}\n(n={len(sub)})" for g, sub in grupos], fontsize=8)
        ax.set_title(titulo)
        ax.set_ylim(0, 1.05)
        ax.axhline(d["informal"].mean(), color="gray", ls=":", lw=1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Tasa de informalidad")
    fig.suptitle("Tasa de informalidad por grupo (muestra sin ponderar; "
                 "línea punteada = promedio de la etiqueta principal)",
                 y=0.985, fontsize=11)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURAS / "02_tasa_informalidad_por_grupo.png", dpi=150)
    plt.close(fig)


def fig_numericas(d):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (col, titulo) in zip(axes, [("P208A", "Edad (años)"),
                                        ("P513T", "Horas trabajadas la semana pasada")]):
        datos = [d.loc[d["informal"] == 1, col], d.loc[d["informal"] == 0, col]]
        ax.boxplot(datos, tick_labels=["Informal", "Formal"], patch_artist=True,
                   boxprops=dict(facecolor="#e8d5c4"))
        ax.set_title(titulo)
    fig.suptitle("Variables numéricas según la etiqueta principal", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURAS / "03_variables_numericas.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIGURAS.mkdir(parents=True, exist_ok=True)
    d = preparar(pd.read_csv(ENTRADA))

    print("Valores faltantes de las variables a usar (%):")
    print((d[["P301B", "P512B", "P513T", "P208A"]].isna().mean() * 100).round(1))
    print(f"P512B con código 'no sabe' (>= 9990): {int((d['P512B'] >= 9990).sum())}")

    tabla = tabla_tasas(d, ["sexo", "area", "edad_grupo", "educacion", "lengua", "tamano"])
    tabla.to_csv(RAIZ / "reports" / "tasas_por_grupo.csv", index=False)
    print("\nTasa de informalidad (etiqueta principal, sin ponderar):")
    print(tabla[["variable", "grupo", "n", "informal_sin_pond"]].round(3).to_string(index=False))

    fig_distribucion(d)
    fig_tasas(d)
    fig_numericas(d)
    print(f"\nFiguras guardadas en: {FIGURAS}")