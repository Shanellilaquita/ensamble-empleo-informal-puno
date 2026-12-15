# Modelos de ensamble para predecir el empleo informal en Puno (ENAHO 2025)

Exposición de Curso: Modelos de ensamble

## Problema
Predecir si un trabajador ocupado de la región Puno tiene empleo informal
usando características personales, educativas y laborales de la ENAHO 2025.

## Objetivos
1. Construir la variable de empleo informal a partir del cuestionario ENAHO.
2. Comparar modelos base (regresión logística, árbol) con modelos de ensamble
   (Random Forest, Gradient Boosting, XGBoost, Stacking).
3. Interpretar qué variables explican la informalidad.

## Datos
ENAHO 2025 (INEI), módulos 03 (Educación), 05 (Empleo e ingresos) y 04 (salud).
Los datos crudos no se incluyen por su tamaño; ver sección de reproducción al final

## Estructura
data/raw · data/processed · notebooks · src · reports/figures
