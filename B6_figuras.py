# -*- coding: utf-8 -*-
"""
B6_figuras.py — Bloque 6: Visualización e interpretación (SIS233)
Genera dos figuras de resultados SIN re-ejecutar el pipeline:
  Figura 1: comparación principal (AUC ROC de los 6 modelos) con incertidumbre (IC 95 %)
  Figura 2: distribución de los datos (clase de mora y días de atraso)
Fuentes de datos (archivos existentes del proyecto):
  - resultados_evaluacion/comparacion_modelos_test.csv  (salida del artefacto, 07/12/2026)
  - data/01_limpio.csv                                  (dataset procesado)
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent
SEED = 42

# ----------------------------------------------------------------------
# Figura 1 — Comparación principal con incertidumbre
# ----------------------------------------------------------------------
res = pd.read_csv(RAIZ / "resultados_evaluacion" / "comparacion_modelos_test.csv")
res["ic_lo"] = res["IC95% AUC"].str.extract(r"([\d.]+) -")[0].astype(float)
res["ic_hi"] = res["IC95% AUC"].str.extract(r"- ([\d.]+)")[0].astype(float)
res = res.sort_values("AUC ROC (test)", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=150)
x = np.arange(len(res))
yerr = np.vstack([res["AUC ROC (test)"] - res["ic_lo"],
                  res["ic_hi"] - res["AUC ROC (test)"]])
ax.errorbar(x, res["AUC ROC (test)"], yerr=yerr, fmt="o", markersize=8,
            lw=1.6, capsize=5, color="#1f4e79", zorder=3,
            label="AUC en la prueba, con IC 95 % (n = 338 créditos, 37 morosos)")
ax.scatter(x, res["AUC-CV (train)"], marker="s", facecolors="none",
           edgecolors="#c0504d", zorder=3,
           label="AUC en validación cruzada (5 pliegues, entrenamiento)")
ax.axhline(0.5, color="gray", ls="--", lw=1.2, label="Azar (AUC = 0,50)")
ax.axhline(0.80, color="#c0504d", ls=":", lw=1.6,
           label="Meta de la hipótesis H1 (AUC = 0,80)")
for i, r in res.iterrows():
    ax.annotate(f'{r["AUC ROC (test)"]:.3f}', (x[i], r["ic_hi"] + 0.012),
                ha="center", fontsize=9, color="#1f4e79")
ax.set_xticks(x)
ax.set_xticklabels(res["Modelo"], fontsize=10)
ax.set_ylim(0.40, 0.92)
ax.set_xlabel("Modelo (algoritmo de aprendizaje automático comparado)")
ax.set_ylabel("AUC ROC (adimensional; 0,5 = azar, 1,0 = perfecto)")
ax.set_title("Comparación del desempeño de los seis modelos: AUC ROC en el conjunto de prueba\n"
             "con intervalos de confianza al 95 % — proyecto de morosidad crediticia, Juliaca 2025–2026",
             fontsize=12)
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
fig.text(0.99, 0.005,
         "Fuente: resultados_evaluacion/comparacion_modelos_test.csv (salida del artefacto 05_evaluacion.ipynb, "
         "ejecución del 07/12/2026) · Script: B6_figuras.py",
         ha="right", fontsize=7.5, color="dimgray")
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(RAIZ / "B6_figura1_comparacion_modelos.png", bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------
# Figura 2 — Distribución de los datos
# ----------------------------------------------------------------------
df = pd.read_csv(RAIZ / "data" / "01_limpio.csv")
n = len(df)
n_mor = int(df["mora"].sum())
n_leve = int(df["dias_mora"].between(1, 7).sum())
p99 = df["dias_mora"].quantile(0.99)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=150)

# panel A: clases
clases = ["No moroso\n(≤ 7 días de atraso)", "Moroso\n(> 7 días de atraso)"]
conteo = [n - n_mor, n_mor]
barras = a1.bar(clases, conteo, color=["#4f81bd", "#c0504d"], width=0.55)
for b, c in zip(barras, conteo):
    a1.annotate(f"{c}\n({c/n*100:.1f} %)", (b.get_x() + b.get_width()/2, c),
                ha="center", va="bottom", fontsize=10)
a1.set_ylim(0, max(conteo) * 1.18)
a1.set_xlabel("Clase de la variable objetivo (mora)")
a1.set_ylabel("Número de créditos (unidades)")
a1.set_title(f"(a) Clases de la variable objetivo\n(n = {n} créditos, 394 clientes)")
a1.grid(axis="y", alpha=0.3)

# panel B: distribución de días de atraso
corte = df["dias_mora"].clip(upper=p99)
a2.hist(corte[df["mora"] == 0], bins=40, color="#4f81bd", alpha=0.85,
        label="No morosos (≤ 7 días)")
a2.hist(corte[df["mora"] == 1], bins=40, color="#c0504d", alpha=0.85,
        label="Morosos (> 7 días)")
a2.axvline(7, color="black", ls="--", lw=1.5, label="Umbral del proyecto (7 días)")
a2.set_xlabel(f"Días de atraso del crédito (días; eje recortado al percentil 99 = {p99:.0f} para visualización)")
a2.set_ylabel("Número de créditos (unidades)")
a2.set_title("(b) Distribución de días de atraso\n(con detalle de la clase morosa)")
a2.legend(fontsize=9)
a2.grid(axis="y", alpha=0.3)

fig.suptitle("Distribución de los datos: clase de morosidad y días de atraso en los 1 358 créditos del dataset\n"
             "(septiembre de 2025 – octubre de 2026, entidad microfinanciera de Juliaca)", fontsize=12)
fig.text(0.99, 0.005,
         "Fuente: data/01_limpio.csv (dataset procesado, salida de 01_limpieza.ipynb) · "
         "Dato crudo: data/raw/dataset original.xlsx · Script: B6_figuras.py",
         ha="right", fontsize=7.5, color="dimgray")
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(RAIZ / "B6_figura2_distribucion_datos.png", bbox_inches="tight")
plt.close(fig)

print("Figuras generadas: B6_figura1_comparacion_modelos.png y B6_figura2_distribucion_datos.png")
print(f"Resumen del dato: {n} créditos | {n_mor} morosos ({n_mor/n*100:.1f} %) | "
      f"ratio {(n-n_mor)/n_mor:.1f} : 1 | atraso leve 1-7 días: {n_leve} créditos | "
      f"máx días de mora: {df['dias_mora'].max():.0f}")
