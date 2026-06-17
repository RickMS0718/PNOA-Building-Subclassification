import os
import subprocess
import multiprocessing
from functools import partial

# =========================================================
# CONFIGURACIÓN
# =========================================================

LASZIP_EXE = r"C:\lastools\bin\laszip.exe"

current_directory = r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered"

output_dir = r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC"

# =========================================================
# PROCESAR ARCHIVO
# =========================================================

def process_file(file_path, output_dir):

    file_name = os.path.splitext(os.path.basename(file_path))[0]

    tmp_las = os.path.join(output_dir, f"{file_name}.las")
    out_laz = os.path.join(output_dir, f"{file_name}.laz")

    # -----------------------------------------------------
    # Saltar si ya existe
    # -----------------------------------------------------

    if os.path.exists(out_laz):
        print(f"⚠️ El archivo ya existe: {out_laz}")
        return

    # =====================================================
    # COMANDO CLOUDCOMPARE
    # =====================================================

    command = [

        r"C:/Program Files/CloudCompare/CloudCompare.exe",

        "-SILENT",

        "-C_EXPORT_FMT", "LAS",

        "-AUTO_SAVE", "OFF",

        "-O", "-GLOBAL_SHIFT", "AUTO", file_path,

        # =================================================
        # RECÁLCULO DE NORMALES
        # =================================================

        "-OCTREE_NORMALS", "2",

        # =================================================
        # MULTIESCALA 0.5
        # =================================================

        "-FEATURE", "VERTICALITY", "0.5",
        "-FEATURE", "PLANARITY", "0.5",
        "-FEATURE", "SURFACE_VARIATION", "0.5",
        "-FEATURE", "OMNIVARIANCE", "0.5",
        "-FEATURE", "EIGENTROPY", "0.5",

        "-ROUGH", "0.5",
        "-UP_DIR", "0", "0", "1",

        # =================================================
        # MULTIESCALA 1
        # =================================================

        "-FEATURE", "VERTICALITY", "1",
        "-FEATURE", "PLANARITY", "1",
        "-FEATURE", "SURFACE_VARIATION", "1",
        "-FEATURE", "OMNIVARIANCE", "1",
        "-FEATURE", "EIGENTROPY", "1",

        "-ROUGH", "1",
        "-UP_DIR", "0", "0", "1",

        # =================================================
        # MULTIESCALA 2
        # =================================================

        "-FEATURE", "VERTICALITY", "2",
        "-FEATURE", "PLANARITY", "2",
        "-FEATURE", "SURFACE_VARIATION", "2",
        "-FEATURE", "OMNIVARIANCE", "2",
        "-FEATURE", "EIGENTROPY", "2",

        "-ROUGH", "2",
        "-UP_DIR", "0", "0", "1",

        # =================================================
        # EXPORTAR NORMALES A SCALAR FIELDS
        # =================================================

        "-NORMALS_TO_SFS",

        # =================================================
        # GUARDAR
        # =================================================

        "-SAVE_CLOUDS", "FILE", tmp_las
    ]

    # =====================================================
    # MOSTRAR COMANDO
    # =====================================================

    print("\n=====================================================")
    print(f"Procesando: {file_name}")
    print("=====================================================")

    print(" ".join(command))

    # =====================================================
    # EJECUTAR
    # =====================================================

    try:

        # CloudCompare
        subprocess.run(command, check=True)

        # Comprimir LAS -> LAZ
        subprocess.run(
            [
                LASZIP_EXE,
                "-i", tmp_las,
                "-o", out_laz
            ],
            check=True
        )

        # Eliminar temporal
        if os.path.exists(tmp_las):
            os.remove(tmp_las)

        print(f"\n✅ OK -> {out_laz}")

    except subprocess.CalledProcessError as e:

        print(f"\n❌ Error procesando {file_name}")
        print(e)

        try:
            if os.path.exists(tmp_las):
                os.remove(tmp_las)
        except OSError:
            pass

# =========================================================
# MAIN
# =========================================================

def main():

    global current_directory

    current_directory = os.path.abspath(current_directory)

    # -----------------------------------------------------
    # Buscar archivos LAS/LAZ
    # -----------------------------------------------------

    las_files = [

        os.path.join(current_directory, f)

        for f in os.listdir(current_directory)

        if f.lower().endswith((".laz", ".las"))
    ]

    # -----------------------------------------------------
    # Validación
    # -----------------------------------------------------

    if not las_files:

        print("❌ No se encontraron archivos .las/.laz")
        return

    # -----------------------------------------------------
    # Crear carpeta salida
    # -----------------------------------------------------

    os.makedirs(output_dir, exist_ok=True)

    # -----------------------------------------------------
    # Filtrar archivos pendientes
    # -----------------------------------------------------

    las_files_to_process = []

    for las_file in las_files:

        file_name = os.path.splitext(
            os.path.basename(las_file)
        )[0]

        laz_output_file = os.path.join(
            output_dir,
            f"{file_name}.laz"
        )

        if not os.path.exists(laz_output_file):
            las_files_to_process.append(las_file)

    # -----------------------------------------------------
    # Validación
    # -----------------------------------------------------

    if not las_files_to_process:

        print("✅ Todos los archivos ya fueron procesados")
        return

    print(f"\nTotal archivos a procesar: {len(las_files_to_process)}")

    # =====================================================
    # MULTIPROCESSING CONTROLADO
    # =====================================================

    cpu_count = 2

    print(f"Usando {cpu_count} procesos")

    with multiprocessing.Pool(cpu_count) as pool:

        pool.map(
            partial(
                process_file,
                output_dir=output_dir
            ),
            las_files_to_process
        )

# =========================================================
# ENTRYPOINT
# =========================================================

if __name__ == "__main__":
    main()