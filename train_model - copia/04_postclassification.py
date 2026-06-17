import laspy
import numpy as np
import geopandas as gpd
from shapely.vectorized import contains
from scipy.spatial import cKDTree
from collections import Counter
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# ==================================================
# CONFIGURACIÓN
# ==================================================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes\muestras_postclass_3")
GPKG_PATH = Path(r"C:\Users\vgonrom\Desktop\vgonrom\80p\muestras\patios_rellenados.gpkg")

# Si True, los puntos de clase 6 dentro de patios se convierten a 75
INCLUDE_CLASS6_IN_PATIO = True    # Cambiar a False para producción si no se desea

# Parámetros para patios (suelo, vegetación, cubiertas...)
BASE_CLASSES = [2, 3, 4, 5, 71, 72, 75]
CLASSES_TO_CONSIDER = BASE_CLASSES.copy()
if INCLUDE_CLASS6_IN_PATIO:
    CLASSES_TO_CONSIDER.append(6)
CLASS_TO_ASSIGN = 75

# Parámetros para corrección de falsos patios
CORRECT_FALSE_PATIOS = True
CANDIDATE_CLASSES = [71, 72, 74, 75]
PROB_FIELDS = {71: 'prob_71', 72: 'prob_72', 74: 'prob_74', 75: 'prob_75'}

# Parámetros para suavizado
APPLY_SMOOTH = True
K_SMOOTH = 8
CLASSES_TO_SMOOTH = [71, 72, 74, 75]

FIELD_NAME = "classification"
NEW_FIELD = "classification_smoothed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# CARGAR POLÍGONOS
# =========================
print("Cargando polígonos de patios...")
gdf_patios = gpd.read_file(GPKG_PATH)
print(f"  {len(gdf_patios)} polígonos cargados.\n")

# =========================
# ACUMULAR MÉTRICAS Y CONTEO CLASE 6
# =========================
all_true_orig = []
all_pred_orig = []
all_true_post = []
all_pred_post = []
total_clase6_global = 0
total_edificio_global = 0

# =========================
files_las = list(INPUT_DIR.glob("*.las"))
files_laz = list(INPUT_DIR.glob("*.laz"))
all_files = sorted(files_las + files_laz)
print(f"Total archivos: {len(all_files)} (.las: {len(files_las)}, .laz: {len(files_laz)})\n")

for las_file in all_files:
    print(f"\nProcesando {las_file.name}")
    las = laspy.read(las_file)
    x = np.asarray(las.x)
    y = np.asarray(las.y)
    classification = np.asarray(las[FIELD_NAME]).copy()

    has_gt = hasattr(las, 'roof_class')
    if has_gt:
        y_true = np.asarray(las.roof_class)
        mask_gt = np.isin(y_true, [71, 72, 74, 75])
        all_true_orig.extend(y_true[mask_gt])
        all_pred_orig.extend(classification[mask_gt])

    # --------------------------------------------------
    # 1️⃣ RECLASIFICACIÓN POR POLÍGONOS DE PATIOS
    # --------------------------------------------------
    inside_any_patio = np.zeros(len(x), dtype=bool)
    for geom in gdf_patios.geometry:
        minx, miny, maxx, maxy = geom.bounds
        bbox_mask = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
        if not np.any(bbox_mask):
            continue
        idx_bbox = np.where(bbox_mask)[0]
        inside = contains(geom, x[idx_bbox], y[idx_bbox])
        inside_any_patio[idx_bbox[inside]] = True
        valid = np.isin(classification[idx_bbox[inside]], CLASSES_TO_CONSIDER)
        classification[idx_bbox[inside][valid]] = CLASS_TO_ASSIGN
    print("  ✔ Reclasificación de patios aplicada")

    # --------------------------------------------------
    # 2️⃣ CORRECCIÓN DE FALSOS PATIOS (solo si hay prob_*)
    # --------------------------------------------------
    if CORRECT_FALSE_PATIOS:
        prob_arrays = {}
        for cls, field in PROB_FIELDS.items():
            if field in las.point_format.extra_dimension_names:
                prob_arrays[cls] = np.asarray(las[field])
            else:
                print(f"  ⚠ Campo {field} no encontrado. No se puede corregir.")
                CORRECT_FALSE_PATIOS = False
                break
        if CORRECT_FALSE_PATIOS:
            false_patio_mask = (classification == 75) & (~inside_any_patio)
            if np.any(false_patio_mask):
                idx_false = np.where(false_patio_mask)[0]
                for i in idx_false:
                    probs = {cls: prob_arrays[cls][i] for cls in CANDIDATE_CLASSES}
                    sorted_classes = sorted(probs, key=probs.get, reverse=True)
                    new_class = sorted_classes[0]
                    classification[i] = new_class
                print(f"  ✔ {np.sum(false_patio_mask)} puntos corregidos (falsos patios)")
            else:
                print("  ✔ Ningún falso patio detectado")
    else:
        print("  ℹ Corrección de falsos patios desactivada")

    # --------------------------------------------------
    # 3️⃣ SUAVIZADO
    # --------------------------------------------------
    if APPLY_SMOOTH:

    # ==================================================
    # SUAVIZADO PROBABILÍSTICO
    # ==================================================

        coords = np.vstack((x, y, np.asarray(las.z))).T

        tree = cKDTree(coords)

        _, idx = tree.query(coords, k=K_SMOOTH)

        new_class = classification.copy()

        if "prob_74" in las.point_format.extra_dimension_names:
            prob74 = np.asarray(las["prob_74"])
        else:
            prob74 = np.zeros(len(classification))

        for i in range(len(classification)):

            if classification[i] not in CLASSES_TO_SMOOTH:
                continue

            # --------------------------------------
            # Proteger fachadas muy seguras
            # --------------------------------------

            if classification[i] == 74 and prob74[i] >= 0.90:
                continue

            neighbor_classes = classification[idx[i]]

            filtered = [
                c for c in neighbor_classes
                if c in CLASSES_TO_SMOOTH
            ]

            if not filtered:
                continue

            most_common = Counter(filtered).most_common(1)[0][0]

            new_class[i] = most_common

        classification = new_class

        print("  ✔ Suavizado aplicado")


    # --------------------------------------------------
    # 4️⃣ CONTAR CLASE 6 FINAL
    # --------------------------------------------------
    n_clase6 = np.sum(classification == 6)
    total_edificio = np.sum(np.isin(classification, [6,71,72,74,75]))
    total_clase6_global += n_clase6
    total_edificio_global += total_edificio
    print(f"  Puntos como clase 6: {n_clase6} / {total_edificio} ({100*n_clase6/total_edificio:.2f}%)")

    # --------------------------------------------------
    # 5️⃣ GUARDAR
    # --------------------------------------------------
    if NEW_FIELD not in las.point_format.extra_dimension_names:
        las.add_extra_dim(laspy.ExtraBytesParams(name=NEW_FIELD, type=np.uint8))
    las[NEW_FIELD] = classification.astype(np.uint8)

    out_path = OUTPUT_DIR / las_file.name
    las.write(out_path)
    print(f"  ✔ Guardado en {out_path.name}")

    if has_gt:
        mask_gt = np.isin(y_true, [71, 72, 74, 75])
        all_true_post.extend(y_true[mask_gt])
        all_pred_post.extend(classification[mask_gt])

# =========================
# EVALUACIÓN FINAL
# =========================
if all_true_orig:
    print("\n" + "="*60)
    print("MÉTRICAS ANTES DEL POST‑PROCESADO")
    print("="*60)
    print(classification_report(all_true_orig, all_pred_orig, labels=[71,72,74,75], zero_division=0))
    pd.DataFrame(confusion_matrix(all_true_orig, all_pred_orig, labels=[71,72,74,75]),
                 index=[71,72,74,75], columns=[71,72,74,75]).to_csv(OUTPUT_DIR / "confusion_antes.csv")

    print("\n" + "="*60)
    print("MÉTRICAS DESPUÉS DEL POST‑PROCESADO")
    print("="*60)
    print(classification_report(all_true_post, all_pred_post, labels=[71,72,74,75], zero_division=0))
    pd.DataFrame(confusion_matrix(all_true_post, all_pred_post, labels=[71,72,74,75]),
                 index=[71,72,74,75], columns=[71,72,74,75]).to_csv(OUTPUT_DIR / "confusion_despues.csv")
else:
    print("No se encontró roof_class. No se calculan métricas.")

# =========================
# RESUMEN CLASE 6
# =========================
if total_edificio_global > 0:
    print("\n" + "="*60)
    print("RESUMEN GLOBAL DE CLASE 6")
    print("="*60)
    print(f"Total puntos edificio: {total_edificio_global}")
    print(f"Puntos clase 6 final: {total_clase6_global} ({100*total_clase6_global/total_edificio_global:.2f}%)")

print("\n✅ Proceso completado")