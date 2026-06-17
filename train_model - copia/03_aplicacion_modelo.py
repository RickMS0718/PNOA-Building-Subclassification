import laspy
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"C:\Users\vgonrom\Desktop\vgonrom\80p\muestras")
OUTPUT_DIR = Path(r"C:\Users\vgonrom\Desktop\vgonrom\80p\muestras\muestras_class_3")
MODEL_PATH = Path(r"C:\Users\vgonrom\Desktop\vgonrom\80p\muestras\resultados_modelo_3\modelo_lgbm.pkl")
THRESHOLDS_PATH = Path(r"C:\Users\vgonrom\Desktop\vgonrom\80p\muestras\resultados_modelo_3\prob_thresholds.json")

ATTRIBUTE_TO_ASSIGN_CLASS = "classification"   # Campo donde se guardará la clasificación final
CLASSES_TO_CONSIDER = [6]                    # Clase original de edificios
TARGET_CLASSES = [71, 72, 74]           # Clases objetivo (sin 73)
OUTPUT_DIR.mkdir(exist_ok=True)

# =========================
# CARGAR MODELO Y UMBRALES
# =========================
model = joblib.load(MODEL_PATH)
FEATURES = model.feature_name_

with open(THRESHOLDS_PATH, 'r') as f:
    THRESHOLDS = json.load(f)   # claves: "71","72","74","75" (como strings)

# =========================
def compute_and_assign_probs(las, mask, X_subset, model, target_classes):
    """Calcula predict_proba y asigna campos prob_{class} a la nube las."""
    if len(X_subset) == 0:
        return
    X_vals = X_subset.values
    try:
        probs = model.predict_proba(X_vals)
    except Exception as e:
        print(f"⚠️ predict_proba falló: {e}")
        return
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

    # =========================
    # FILTRAR PUNTOS DE RUIDO Y SOLAPE (clases 7 y 12)
    # =========================
    classification_orig = np.asarray(las.classification)
    mask_no_noise = (classification_orig != 7) & (classification_orig != 12)
    # Aplicamos la máscara a los puntos: si queremos eliminar esos puntos del análisis,
    # pero no podemos borrarlos del LAS; solo los ignoramos para la clasificación.
    # Lo haremos más adelante: seleccionamos puntos que sean clase 6 Y no sean ruido/solape.
    # Pero como los puntos de ruido/solape no son clase 6, ya no se consideran.
    # No obstante, por seguridad, añadimos la condición a la máscara de clasificación.

    # Construir DataFrame con todas las dimensiones
    data = {}
    for dim in las.point_format.dimension_names:
        data[dim] = np.asarray(las[dim])
    df = pd.DataFrame(data)
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    # Asegurar que existan las características del modelo
    for col in FEATURES:
        if col not in df.columns:
            print(f"⚠️ Falta columna {col} → rellenando con NaN")
            df[col] = np.nan

    # =========================
    # FILTRAR PUNTOS A CLASIFICAR (clase 6 y sin ruido/solape)
    # =========================
    # La máscara de puntos válidos: clase 6, no ruido, no solape
    mask = (classification_orig == 6) & (classification_orig != 7) & (classification_orig != 12)
    # Nota: classification_orig es array; la segunda y tercera condiciones son redundantes
    # porque si es 6 ya no es 7 ni 12. Se dejan por claridad.

    if not np.any(mask):
        print("⚠️ No hay puntos a clasificar")
        # Copiar el archivo original sin cambios
        las.write(out_path)
        return

    # Seleccionar solo los puntos que cumplen la máscara
    X_subset = df.loc[mask, FEATURES]

    # =========================
    # PREDICCIÓN CON PROBABILIDADES
    # =========================
    X_vals = X_subset.values
    probs = model.predict_proba(X_vals)               # shape: (n_points, n_classes)
    model_classes = np.array(model.classes_, dtype=int)
    # Clase predicha (índice de máxima probabilidad)
    pred_indices = np.argmax(probs, axis=1)
    pred_subset = model_classes[pred_indices]

    # =========================
    # APLICAR UMBRALES DE PROBABILIDAD
    # =========================
    # Para cada punto, obtener la probabilidad de la clase predicha
    prob_of_pred = probs[np.arange(len(pred_indices)), pred_indices]
    # Crear array de umbrales para cada punto según la clase predicha
    thresholds_array = np.array([THRESHOLDS[str(cls)] for cls in pred_subset])
    # Si la probabilidad es menor que el umbral, cambiar la predicción a 6 (sin clasificar)
    low_conf = prob_of_pred < thresholds_array
    pred_subset[low_conf] = 6

    # =========================
    # ASIGNAR PROBABILIDADES (prob_71, prob_72, prob_74, prob_75)
    # =========================
    compute_and_assign_probs(las, mask, X_subset, model, TARGET_CLASSES)

    # =========================
    # CREAR ARRAY FINAL DE CLASIFICACIÓN
    # =========================
    final_class = classification_orig.copy()
    # Reemplazar solo donde mask es True
    final_class[mask] = pred_subset

    # =========================
    # AÑADIR/ACTUALIZAR CAMPO DE CLASIFICACIÓN
    # =========================
    if ATTRIBUTE_TO_ASSIGN_CLASS not in las.point_format.dimension_names:
        las.add_extra_dim(laspy.ExtraBytesParams(name=ATTRIBUTE_TO_ASSIGN_CLASS, type=np.uint8))
    las[ATTRIBUTE_TO_ASSIGN_CLASS] = final_class

    # =========================
    # GUARDAR
    # =========================
    las.write(out_path)
    print(f"✔ {out_path.name}")

# =========================
def main():
    # Leer tanto .las como .laz
    files_las = list(INPUT_DIR.glob("*.las"))
    files_laz = list(INPUT_DIR.glob("*.laz"))
    files = files_las + files_laz
    files = sorted(files)

    print(f"Total archivos encontrados: {len(files)} (.las: {len(files_las)}, .laz: {len(files_laz)})\n")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        try:
            process_file(f)
        except Exception as e:
            print(f"Error procesando {f.name}: {e}")

if __name__ == "__main__":
    main()