import laspy
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json

# =========================
# CONFIG (cambia según la tanda)
# =========================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC\Nt12_metricsCC_znorm")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC\Nt12_metricsCC_znorm\Nt12_classified")
MODEL_PATH = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes\resultados_modelo_3\modelo_lgbm.pkl")
THRESHOLDS_PATH = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes\resultados_modelo_3\prob_thresholds.json")

CLASSES_TO_CONSIDER = [6]       # solo clase edificio original
TARGET_CLASSES = [71, 72, 74]   # modelo de 3 clases

OUTPUT_DIR.mkdir(exist_ok=True)

# =========================
# CARGAR MODELO Y UMBRALES
# =========================
model = joblib.load(MODEL_PATH)
FEATURES = model.feature_name_

with open(THRESHOLDS_PATH, 'r') as f:
    THRESHOLDS = json.load(f)   # claves: "71","72","74"

# =========================
def compute_and_assign_probs(las, mask, X_subset, model, target_classes):
    if len(X_subset) == 0:
        return
    X_vals = X_subset.values
    probs = model.predict_proba(X_vals)
    model_classes = np.array(model.classes_, dtype=int)
    n_points = len(mask)
    for c in target_classes:
        if c in model_classes:
            idx = int(np.where(model_classes == c)[0][0])
            vals = probs[:, idx].astype(np.float32)
        else:
            vals = np.zeros(X_vals.shape[0], dtype=np.float32)
        full_arr = np.zeros(n_points, dtype=np.float32)
        full_arr[np.where(mask)[0]] = vals
        field_name = f"prob_{c}"
        if field_name not in las.point_format.extra_dimension_names:
            las.add_extra_dim(laspy.ExtraBytesParams(name=field_name, type=np.float32))
        las[field_name] = np.round(full_arr, 3).astype(np.float32)

# =========================
def process_file(f):
    out_path = OUTPUT_DIR / f.name
    if out_path.exists():
        print(f"⏭️ {f.name}")
        return
    print(f"Procesando {f.name}")

    las = laspy.read(f)
    classification_orig = np.asarray(las.classification)

    # Construir DataFrame
    data = {}
    for dim in las.point_format.dimension_names:
        data[dim] = np.asarray(las[dim])
    df = pd.DataFrame(data)
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    # Máscara: puntos clase 6 (edificios)
    mask = (classification_orig == 6)
    if not np.any(mask):
        print("⚠️ No hay puntos a clasificar")
        las.write(out_path)
        return

    X_subset = df.loc[mask, FEATURES]

    # Predicción con probabilidades
    X_vals = X_subset.values
    probs = model.predict_proba(X_vals)
    model_classes = np.array(model.classes_, dtype=int)
    pred_indices = np.argmax(probs, axis=1)
    pred_subset = model_classes[pred_indices]

    # Aplicar umbrales
    prob_of_pred = probs[np.arange(len(pred_indices)), pred_indices]
    thresholds_array = np.array([THRESHOLDS[str(cls)] for cls in pred_subset])
    low_conf = prob_of_pred < thresholds_array
    pred_subset[low_conf] = 6

    # Asignar probabilidades (para postprocesado)
    compute_and_assign_probs(las, mask, X_subset, model, TARGET_CLASSES)

    # Crear array final y sobrescribir classification
    final_class = classification_orig.copy()
    final_class[mask] = pred_subset
    las.classification = final_class.astype(np.uint8)

    # Guardar
    las.write(out_path)
    print(f"✔ {out_path.name}")

# =========================
def main():
    files = list(INPUT_DIR.glob("*.laz")) + list(INPUT_DIR.glob("*.las"))
    files = sorted(files)
    print(f"Total archivos: {len(files)}")
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        try:
            process_file(f)
        except Exception as e:
            print(f"Error en {f.name}: {e}")

if __name__ == "__main__":
    main()