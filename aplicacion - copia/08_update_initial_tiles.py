import laspy
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
import shutil

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"C:\Users\vgonrom.UPVNET\Desktop\proyectos\cotesa_urbano\pnoa_lidar_pv_rioja\20p\tanda_2")
CLASSIFIED_DIR = Path(r"C:\Users\vgonrom.UPVNET\Desktop\proyectos\cotesa_urbano\pnoa_lidar_pv_rioja\20p\tanda_2\tiles_buildings_clipped\with_metrics\with_metrics_znorm\postclassified")
OUTPUT_DIR = Path(r"D:\tanda_2")

CLASSIFICATION_ATTRIBUTE_PREDICTED = "classification_smoothed" #Campo con la clasificación predicha por el modelo
CLASSIFICATION_ATTRIBUTE_FINAL = "classification"  #Campo donde sobreescribir la clasificación; en principio, no tocar

MAX_DISTANCE = 0.01  # metros

OUTPUT_DIR.mkdir(exist_ok=True)

# Lista para almacenar los archivos que fallaron
archivos_fallidos = []

# =========================
def process_file(original_path):
    original_path = Path(original_path)
    classified_path = CLASSIFIED_DIR / original_path.name
    out_path = OUTPUT_DIR / original_path.name

    if out_path.exists():
        print(f"⏭️ {original_path.name}")
        return

    if not classified_path.exists():
        print(f"⚠️ No existe clasificado → copiando original: {original_path.name}")
        try:
            # Copia binaria (funciona con COPC)
            shutil.copy2(original_path, out_path)
            print(f"✔ Copiado {out_path.name}")
        except Exception as e:
            print(f"❌ Error al copiar {original_path.name}: {e}")
            archivos_fallidos.append(original_path.name)
        return

    print(f"Procesando {original_path.name}")
    try:
        las_orig = laspy.read(original_path)
        las_clf = laspy.read(classified_path)

        orig_xy = np.vstack((las_orig.x, las_orig.y)).T
        clf_xy = np.vstack((las_clf.x, las_clf.y)).T

        orig_class = np.asarray(las_orig[CLASSIFICATION_ATTRIBUTE_FINAL])
        clf_class = np.asarray(las_clf[CLASSIFICATION_ATTRIBUTE_PREDICTED])

        tree = cKDTree(clf_xy)
        dist, idx = tree.query(orig_xy, k=1)

        mask = dist < MAX_DISTANCE

        updated_class = orig_class.copy()
        updated_class[mask] = clf_class[idx[mask]]

        las_orig[CLASSIFICATION_ATTRIBUTE_FINAL] = updated_class

        # Intentar escribir (podría fallar si el original es COPC)
        try:
            las_orig.write(out_path)
            print(f"✔ Guardado {out_path.name} | Actualizados: {np.sum(mask)} puntos")
        except Exception as e:
            print(f"❌ Error al escribir {out_path.name}: {e}")
            archivos_fallidos.append(original_path.name)

    except Exception as e:
        print(f"❌ Error procesando {original_path.name}: {e}")
        archivos_fallidos.append(original_path.name)

# =========================
def main():
    files = list(INPUT_DIR.glob("*.laz")) + list(INPUT_DIR.glob("*.las"))
    print(f"Total archivos: {len(files)}\n")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        process_file(f)

    print("\n" + "="*50)
    if archivos_fallidos:
        print(f"⚠️ Se produjeron errores en {len(archivos_fallidos)} archivos:")
        for name in archivos_fallidos:
            print(f"   - {name}")
    else:
        print("✅ Todos los archivos se procesaron correctamente.")
    print("="*50)

if __name__ == "__main__":
    main()