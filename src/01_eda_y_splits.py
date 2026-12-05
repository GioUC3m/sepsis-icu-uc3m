import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RAW_DIR = os.path.join("data", "raw")
SPLITS_DIR = "splits"
RESULTS_DIR = "results"
os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42

def escanear_hospital(carpeta, nombre_hospital):
    archivos = sorted(glob.glob(os.path.join(RAW_DIR, carpeta, "*.psv")))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos .psv en {os.path.join(RAW_DIR, carpeta)}")

    registros = []
    nans_acumulados = None
    total_horas = 0

    print(f"Escaneando Hospital {nombre_hospital} ({len(archivos)} pacientes)...")
    for ruta in tqdm(archivos):
        patient_id = os.path.splitext(os.path.basename(ruta))[0]
        df = pd.read_csv(ruta, sep="|")

        if nans_acumulados is None:
            nans_acumulados = pd.Series(0, index=df.columns, dtype="int64")

        n_horas = len(df)
        total_horas += n_horas
        nans_acumulados += df.isna().sum()

        tiene_sepsis = int(df["SepsisLabel"].max() == 1)
        sepsis_al_ingreso = int(df["SepsisLabel"].iloc[0] == 1)

        registros.append({
            "patient_id": patient_id,
            "hospital": nombre_hospital,
            "filepath": ruta.replace("\\", "/"),
            "n_hours": n_horas,
            "has_sepsis": tiene_sepsis,
            "septic_at_admission": sepsis_al_ingreso,
        })

    df_pacientes = pd.DataFrame(registros)
    pct_nans = (nans_acumulados / total_horas * 100).round(2)
    return df_pacientes, pct_nans

df_A, nans_A = escanear_hospital("training_setA", "A")
df_B, nans_B = escanear_hospital("training_setB", "B")
df_todos = pd.concat([df_A, df_B], ignore_index=True)

# División estratificada por PACIENTE: 70% train, 15% val, 15% test
estrato = df_todos["hospital"] + "_" + df_todos["has_sepsis"].astype(str)
train_df, temp_df = train_test_split(df_todos, test_size=0.30, random_state=SEED, stratify=estrato)

estrato_temp = temp_df["hospital"] + "_" + temp_df["has_sepsis"].astype(str)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=estrato_temp)

train_df = train_df.copy(); train_df["split"] = "train"
val_df = val_df.copy();     val_df["split"] = "val"
test_df = test_df.copy();   test_df["split"] = "test"

df_splits = pd.concat([train_df, val_df, test_df], ignore_index=True)

# Subconjunto rápido (25% estratificado) para entrenar modelos pesados en portátil
estrato_sub = df_splits["split"] + "_" + df_splits["hospital"] + "_" + df_splits["has_sepsis"].astype(str)
_, sub_df = train_test_split(df_splits, test_size=0.25, random_state=SEED, stratify=estrato_sub)
df_splits["dev_subset"] = df_splits["patient_id"].isin(set(sub_df["patient_id"])).astype(int)

ruta_splits = os.path.join(SPLITS_DIR, "patient_splits.csv")
df_splits.to_csv(ruta_splits, index=False)

# Generar resumen para imprimir y guardar
lineas = []
lineas.append("=" * 60)
lineas.append("RESUMEN EXPLORATORIO (EDA) - PHYSIONET 2019")
lineas.append("=" * 60)
for hosp, g in df_splits.groupby("hospital"):
    n_p = len(g)
    n_s = g["has_sepsis"].sum()
    n_adm = g["septic_at_admission"].sum()
    med_h = g["n_hours"].median()
    lineas.append(
        f"Hospital {hosp}: {n_p} pacientes | Con sepsis: {n_s} ({n_s/n_p*100:.2f}%) | "
        f"Sépticos hora 0: {n_adm} | Estancia mediana: {med_h} h"
    )

nans_media = ((nans_A + nans_B) / 2).drop("SepsisLabel").sort_values()
lineas.append("\n--- Top 8 variables MÁS medidas (% de NaN) ---")
lineas.append(nans_media.head(8).to_string())
lineas.append("\n--- Top 8 variables MENOS medidas (% de NaN) ---")
lineas.append(nans_media.tail(8).to_string())

lineas.append("\n--- Reparto final de pacientes (Train / Val / Test) ---")
resumen_splits = df_splits.groupby(["split", "hospital"]).agg(
    pacientes=("patient_id", "count"),
    tasa_sepsis=("has_sepsis", lambda x: round(x.mean() * 100, 2)),
    pacientes_dev_subset=("dev_subset", "sum"),
)
lineas.append(resumen_splits.to_string())
lineas.append("=" * 60)

texto_resumen = "\n".join(lineas)
print("\n" + texto_resumen)

with open(os.path.join(RESULTS_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write(texto_resumen)
