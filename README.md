# Early Sepsis Prediction from Irregular and Incomplete ICU Data (PhysioNet 2019)

Proyecto 3 — Predicción temprana de sepsis en UCI a partir de series temporales irregulares e incompletas (Hospitales A y B de PhysioNet/CinC Challenge 2019).

## Preguntas de Investigación (Research Questions)
1. **RQ1 (Informative Missingness & Irregularidad):** ¿Mejora la predicción temprana y la calibración al modelar el decaimiento temporal y las máscaras de observación (**GRU-D**) frente a imputación causal *forward-fill* en modelos tabulares (**LightGBM**)?
2. **RQ2 (Generalización entre hospitales):** ¿Cuánto cae el rendimiento al entrenar exclusivamente en el Hospital A y evaluar en el Hospital B (y viceversa) debido al cambio de prevalencia (8.80% vs. 5.71%) y protocolos clínicos?

## Estructura del Repositorio
- `splits/patient_splits.csv`: División estratificada fija por **paciente** (70% train / 15% val / 15% test) + `dev_subset` (25%).
- `src/00_descargar_datos.py`: Descarga automática de los 40.336 pacientes (`.psv`) desde PhysioNet S3 en `data/raw/`.
- `src/01_eda_y_splits.py`: Análisis exploratorio (EDA) y generación de splits sin *data leakage*.
- `src/metrics.py`: Utility Score oficial de PhysioNet 2019, AUPRC, AUROC, Brier Score y ECE.
- `src/02_baseline_lgbm.py`: Baseline LightGBM (solo valores *ffill* vs. valores + máscaras + `delta_t`).
- `src/03_train_grud.py`: Implementación de GRU-D (Che et al., 2018) + comparativa multi-semilla (`seeds = [42, 100, 2026]`).
- `requirements.txt`: Dependencias del proyecto.

## Cómo reproducir el pipeline desde cero
1. Clonar el repositorio e instalar librerías:
   - `git clone https://github.com/GioVR20/sepsis-icu-uc3m.git`
   - `cd sepsis-icu-uc3m`
   - `pip install -r requirements.txt`
2. Descargar los datos oficiales (40.336 pacientes):
   - `python src/00_descargar_datos.py`
3. Ejecutar Baseline (LightGBM) y GRU-D en validación:
   - `python src/02_baseline_lgbm.py`
   - `python src/03_train_grud.py`

## Reglas del Equipo (Anti-Leakage)
- **Usar siempre `splits/patient_splits.csv`**: nunca recalcular splits ni dividir por horas sueltas.
- **`test` está bloqueado**: toda la exploración y ajuste se hace en `split == "val"`. El conjunto `split == "test"` solo se abre una única vez al final para la tabla definitiva del póster.
- **Reportar siempre incertidumbre**: entrenar con las 3 semillas (`[42, 100, 2026]`) y reportar `media ± std`.

## Resultados Actuales en Validación (`dev_subset`, 3 semillas)

| Modelo | Utility Score | AUPRC | AUROC | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Tabular + Máscaras)** | **0.3744 ± 0.0097** | 0.0821 ± 0.0056 | **0.8122 ± 0.0027** | 0.0210 ± 0.0008 | 0.0137 ± 0.0014 |
| **GRU-D (Decaimiento entrenable)** | 0.3453 ± 0.0099 | **0.0863 ± 0.0071** | 0.7874 ± 0.0065 | **0.0187 ± 0.0014** | **0.0099 ± 0.0041** |

## Tareas Pendientes para el Equipo
- [ ] **Modelo 2 de los papers:** Implementar **SeFT** o **mTAN** reutilizando `src/03_train_grud.py` y `src/metrics.py`.
- [ ] **RQ2 (Cross-Hospital):** Entrenar en Hospital A y evaluar en Hospital B (y viceversa).
- [ ] **Interpretabilidad (2 análisis):** Permutación de máscaras (fisiología vs. comportamiento médico) y estudio de casos hora a hora + pacientes sépticos en hora 0.
- [ ] **Evaluación final en `test` + Póster A0** en Overleaf (*Gemini beamerposter*).
