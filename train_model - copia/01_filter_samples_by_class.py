import os
from pathlib import Path

import laspy
import numpy as np

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes")

OUTPUT_DIR.mkdir(exist_ok=True)

# clases que quieres mantener
VALID_CLASSES = [71, 72, 74]   # Cuidado, comprobad si las clases siguen siendo estas

CLASS_ATTRIBUTE = "roof_class"


# =========================
# FUNCIÓN PRINCIPAL
# =========================
def process_las(file_path):
    file_path = Path(file_path)
    out_path = OUTPUT_DIR / file_path.name

    # 🔥 evitar reprocesar
    if out_path.exists():
        print(f"⏭️ Saltando {file_path.name}")
        return

    print(f"Procesando {file_path.name}")

    try:
        las = laspy.read(file_path)

        # 🔥 comprobar que existe la dimensión
        if not hasattr(las, CLASS_ATTRIBUTE):
            print(f"⚠️ {file_path.name} no tiene el campo de clasificación indicado")
            return

        # 🔥 filtro vectorizado (rápido)
        mask = np.isin(las[CLASS_ATTRIBUTE], VALID_CLASSES)

        if not np.any(mask):
            print(f"⚠️ {file_path.name} sin puntos válidos")
            return

        # 🔥 crear nuevo LAS con mismos metadatos
        new_las = laspy.LasData(las.header)

        # copiar puntos filtrados
        new_las.points = las.points[mask]

        # guardar
        new_las.write(out_path)

        print(f"✔ Guardado: {out_path.name}")

    except Exception as e:
        print(f"❌ Error en {file_path.name}: {e}")


# =========================
# MAIN
# =========================
def main():
    # Buscar tanto .las como .laz
    files_las = list(INPUT_DIR.glob("*.las"))
    files_laz = list(INPUT_DIR.glob("*.laz"))
    files = files_las + files_laz

    print(f"Total archivos: {len(files)} (.las: {len(files_las)}, .laz: {len(files_laz)})\n")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        process_las(f)


if __name__ == "__main__":
    main()