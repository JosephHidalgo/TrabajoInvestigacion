# Modelo predictivo de morosidad crediticia — Juliaca

**Proyecto de tesis** · Universidad Nacional del Altiplano (FIMEES — Ing. de Sistemas)
Modelo de aprendizaje automático para anticipar la morosidad crediticia con la
información disponible al momento de otorgar el crédito, aplicado a una entidad
microfinanciera del contexto urbano-comercial de Juliaca, Perú.

**Resultado principal:** XGBoost, AUC ROC = 0,730 en la prueba (IC 95 %: 0,634–0,813);
la mora observada crece de 2,9 % a 23,5 % entre los quintiles extremos de riesgo.

---

## 1. Estructura del proyecto

```
FINAL/
├── 01_limpieza.ipynb            # Lectura del crudo, tidy, anonimización, variable objetivo
├── 02_eda.ipynb                 # Análisis exploratorio (faltantes, mora por perfil, cohortes)
├── 03_preprocesamiento.ipynb    # Codificación, selección de variables, partición 75/25
├── 04_modelado.ipynb            # 6 algoritmos + optimización bayesiana + validación cruzada
├── 05_evaluacion.ipynb          # Métricas en prueba, quintiles, importancia, robustez
├── requirements.txt             # Dependencias con versión exacta (Python 3.11.3)
├── B6_figuras.py                # Figuras del bloque 6 (solo lee resultados, no entrena)
├── data/
│   ├── raw/                     # DATO CRUDO (confidencial, no publicar)
│   │   ├── dataset original.xlsx                # original registrado (50 variables)
│   │   ├── dataset original.tidy                # conversión fiel a texto
│   │   ├── dataset con filtrado de datos personales.xlsx  # copia idéntica del original,
│   │   │                                        # bajo el nombre que lee 01_limpieza
│   │   └── Diccionario de datos.docx / .pdf
│   ├── dataset.csv, 01_limpio.csv, 02_eda_limpio.csv   # salidas de 01 y 02
│   └── 03_train.csv, 03_test.csv                      # salida de 03 (modelado)
├── resultados_modelado/         # Salidas de 04 (comparacion_auc_cv.csv, hiperparametros.json,
│                                 #   modelos_entrenados.joblib)
├── resultados_evaluacion/       # Salidas de 05 (comparacion_modelos_test.csv, resumen.txt,
│                                 #   mora_por_quintil.csv, figuras, modelo_final.joblib, ...)
├── clon_limpio/                 # Repositorio git del artefacto (ejecución limpia)
│   ├── ejecutar_todo.bat        # Ejecución automatizada de principio a fin
│   ├── requirements.txt, LEEME.md
│   └── (mismos notebooks, datos y resultados, versionados)
└── (documentos: borrador de tesis, anexos e informes de los bloques 5–9)
```

> **Nota sobre el archivo de entrada.** El notebook `01_limpieza.ipynb` lee
> `data/raw/dataset con filtrado de datos personales.xlsx` (nombre histórico). Ese
> archivo es una **copia idéntica** de `dataset original.xlsx` — mismo contenido y
> mismo hash SHA-256 (`746133951de28096a8280eb3fc01ba73595f5cd23615b06a2d2e6f91b2a58a7b`) —
> incluida para que la cadena ejecute sin depender de carpetas externas.

## 2. Requisitos

- **Python 3.11.3** (el que produjo los resultados registrados).
- Dependencias con versión exacta en `requirements.txt`:
  numpy 2.4.6 · pandas 2.3.0 · scikit-learn 1.6.1 · xgboost 3.0.2 · lightgbm 4.7.0 ·
  imbalanced-learn 0.13.0 · optuna 5.0.0 · matplotlib 3.10.3 · seaborn 0.13.2 ·
  joblib 1.4.2 · scipy 1.16.0 · openpyxl 3.1.5 · jupyter 1.0.0.

## 3. Cómo ejecutar

### Opción A — Rápida (todo ya está en la carpeta)

1. Abrir Jupyter desde esta carpeta raíz: `jupyter notebook`
2. Ejecutar los notebooks **en orden**: `01_limpieza` → `02_eda` →
   `03_preprocesamiento` → `04_modelado` → `05_evaluacion`.

### Opción B — Entorno limpio automatizado (recomendada para reproducibilidad)

```
cd clon_limpio
ejecutar_todo.bat
```

El script crea un entorno virtual nuevo (`.venv`), instala `requirements.txt`
con versiones exactas y ejecuta los cinco notebooks de principio a fin con
`nbconvert`. Duración total: **~30 minutos** (el paso 04, con optimización
bayesiana de 6 algoritmos, concentra ~23 min).

### Opción C — Entorno limpio manual

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace 01_limpieza.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_preprocesamiento.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_modelado.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_evaluacion.ipynb
```

## 4. Cadena de ejecución

| Paso | Notebook | Lee | Escribe | Duración aprox. |
|---|---|---|---|---|
| 1 | 01_limpieza | `data/raw/*.xlsx` | `data/01_limpio.csv` | < 1 min |
| 2 | 02_eda | `data/01_limpio.csv` | `data/02_eda_limpio.csv` | ~2 min |
| 3 | 03_preprocesamiento | `data/02_eda_limpio.csv` | `data/03_train.csv`, `data/03_test.csv` | < 1 min |
| 4 | 04_modelado | `data/03_train.csv`, `03_test.csv` | `resultados_modelado/` (3 archivos) | ~23 min |
| 5 | 05_evaluacion | `data/03_*.csv`, `resultados_modelado/modelos_entrenados.joblib` | `resultados_evaluacion/` (10 archivos) | ~3 min |

Todos los notebooks usan **rutas relativas a esta carpeta raíz**: ejecutar desde
otra ubicación rompe la cadena.

## 5. Salidas esperadas

- `resultados_modelado/`: `comparacion_auc_cv.csv` (AUC de validación cruzada de
  los 6 modelos), `hiperparametros.json` (configuración óptima), `modelos_entrenados.joblib`.
- `resultados_evaluacion/`: `comparacion_modelos_test.csv` (métricas completas en la
  prueba, sin redondear), `resumen.txt` (síntesis del artefacto), `mora_por_quintil.csv`,
  `smote_vs_sin_smote.csv`, `anomalias_vs_supervisado.csv`, `importancia_variables.csv`,
  `curvas_roc_pr.png`, `matriz_confusion.png`, `importancia_variables.png`, `modelo_final.joblib`.

## 6. Reproducibilidad

- **Semilla global 42** en los cinco notebooks (partición, validación y entrenamiento).
- **Integridad del dato crudo** verificable con hash SHA-256 (tabla completa en
  `Anexo_Integridad_del_dato_y_plan_de_proteccion.docx`):
  ```
  Get-FileHash "data\raw\dataset original.xlsx" -Algorithm SHA256
  ```
- **Versionado**: el artefacto completo (notebooks + datos + resultados) está en el
  repositorio git `clon_limpio/`. Commit inicial de registro:
  `17b9a843c135a20c5f2fe249fa73c26bf0dcea5a`. Ejecución registrada que produjo los
  resultados de la tesis: **07/12/2026, 12:18–12:21**.
- Nota: la paralelización interna de Optuna puede mover la tercera cifra decimal
  del AUC entre corridas; el ordenamiento de los modelos se mantiene estable.

## 7. Confidencialidad

`data/raw/` contiene el reporte de cartera con datos identificativos (código de
cliente, fecha de nacimiento y datos de 6 avales). **No publicar ni subir a
repositorios remotos** (Ley N.° 29733). Los únicos archivos aptos para difusión
son los conjuntos anonimizados de modelado (`data/03_train.csv`, `data/03_test.csv`)
y los resultados agregados. El dato se usa bajo acuerdo de confidencialidad con la
entidad, con fines exclusivamente académicos.

## 8. Documentación asociada

| Documento | Contenido |
|---|---|
| `Borrador_Tesis_Joseph_Hidalgo.docx/.pdf` | Tesis completa (capítulos I–VII y anexos) |
| `Anexo_Integridad_del_dato_y_plan_de_proteccion.docx` | Hash SHA-256, procedencia y plan de datos |
| `Informe_Reproducibilidad_Diseno_Experimental.docx` | Ejecución, diseño experimental y resultados brutos |
| `B5_Preparacion_y_Analisis.docx` | Bitácora, análisis, IC y tamaños del efecto, sensibilidad |
| `B6_Visualizacion_e_Interpretacion.docx` + `B6_figuras.py` | Figuras, interpretación y trazabilidad |
| `B7_Discusion_y_Conclusiones.docx` | Matriz objetivo–hallazgo–afirmación, discusión, conclusiones |
| `B8_Informe_y_Manuscrito.docx` | Resumen/abstract, revista objetivo, métodos, declaración de IA |
| `B9_Autoevaluacion_CTA.docx` | Autoevaluación de la cadena de trazabilidad (E1–E8) |
| `po.docx` | Guion de sustentación (17–20 min) con preguntas probables del jurado |

---

*Joseph Henry Hidalgo Neira · 2026*
