import laspy
import numpy as np
from pathlib import Path

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"C:\Users\vgonrom.UPVNET\Desktop\proyectos\cotesa_urbano\pnoa_lidar_pv_rioja\20p\prueba\filtered_by_class\classified")
OUTPUT_DIR = Path(r"C:\Users\vgonrom.UPVNET\Desktop\proyectos\cotesa_urbano\pnoa_lidar_pv_rioja\20p\prueba\filtered_by_class\classified\with_errors")

OUTPUT_DIR.mkdir(exist_ok=True)

# Indicar qué campos tienen la predicción y la verdad terreno
PRED_ATTRIBUTE = "classification"
TRUE_ATTRIBUTE = "roof_class"

# Indicar qué diferencia queremos tener en cuenta para la visualización (valor en predicción y en verdad terreno)
ERROR_CONDITIONS = [
    {"pred": 75, "true": 74}
]

# =========================
# CONTADOR GLOBAL
# =========================
file_error_counts = {}

# =========================
def process_file(f):

    print(f"\nProcesando {f.name}")
    out_path = OUTPUT_DIR / f.name

    las = laspy.read(f)

    # =========================
    # COMPROBAR CAMPOS
    # =========================
    if PRED_ATTRIBUTE not in las.point_format.dimension_names:
        print(f"⚠️ No existe {PRED_ATTRIBUTE}")
        return

    if TRUE_ATTRIBUTE not in las.point_format.dimension_names:
        print(f"⚠️ No existe {TRUE_ATTRIBUTE}")
        return

    pred = np.asarray(las[PRED_ATTRIBUTE])
    true = np.asarray(las[TRUE_ATTRIBUTE])

    # =========================
    # MÁSCARA DE ERROR
    # =========================
    mask = np.zeros(len(pred), dtype=bool)

    for cond in ERROR_CONDITIONS:
        mask |= (
            (pred == cond["pred"]) &
            (true == cond["true"])
        )

    # =========================
    # CREAR CAMPO Difference
    # =========================
    diff = np.zeros(len(pred), dtype=np.uint8)
    diff[mask] = 1

    # =========================
    # AÑADIR CAMPO
    # =========================
    FIELD_NAME = "Difference"

    if FIELD_NAME not in las.point_format.dimension_names:
        las.add_extra_dim(
            laspy.ExtraBytesParams(name=FIELD_NAME, type=np.uint8)
        )

    las[FIELD_NAME] = diff

    # =========================
    # GUARDAR
    # =========================
    las.write(out_path)

    # =========================
    # CONTAR ERRORES
    # =========================
    num_errors = int(np.sum(mask))
    file_error_counts[f.name] = num_errors

    print(f"✔ Guardado {out_path.name} | Errores: {num_errors}")


# =========================
def main():

    files = list(INPUT_DIR.glob("*.las"))

    print(f"Total archivos: {len(files)}")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        process_file(f)

    # =========================
    # RANKING FINAL
    # =========================
    print("\n=== RANKING DE ERRORES POR FICHERO ===")

    sorted_files = sorted(
        file_error_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for name, count in sorted_files:
        print(f"{name} → {count} errores")

    print("\n✔ PROCESO COMPLETADO")


if __name__ == "__main__":
    main()