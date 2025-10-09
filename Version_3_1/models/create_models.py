import os
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Configuración usando rutas relativas
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASET_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "artificial_dataset"
MODELS_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "modelos_entrenados"
MODELS_DIR.mkdir(exist_ok=True, parents=True)


def cargar_dataset(dataset_dir: Path):
    """
    Carga todas las imágenes y sus etiquetas desde el dataset artificial.
    El dataset está organizado en subdirectorios por carácter.
    """
    imagenes = []
    etiquetas = []

    # Validar que existe el directorio
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Directorio de dataset no encontrado: {dataset_dir}")

    # Recorrer cada subdirectorio (cada carácter)
    subdirs = [d for d in dataset_dir.iterdir() if d.is_dir()]

    if not subdirs:
        raise ValueError(f"No se encontraron subdirectorios en {dataset_dir}")

    print(f"Procesando {len(subdirs)} caracteres...")

    for char_dir in subdirs:
        # El nombre del directorio es la etiqueta del carácter
        etiqueta = char_dir.name

        # Obtener todas las imágenes del carácter
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = [f for f in char_dir.iterdir()
                       if f.suffix.lower() in image_extensions]

        if not image_files:
            print(f"⚠ Sin imágenes en {char_dir.name}")
            continue

        # Cargar cada imagen
        for img_path in image_files:
            try:
                # Cargar imagen en escala de grises
                img = Image.open(img_path).convert('L')
                img_array = np.array(img).flatten()  # Aplanar a vector 1D

                imagenes.append(img_array)
                etiquetas.append(etiqueta)
            except Exception as e:
                print(f"⚠ Error cargando {img_path.name}: {str(e)}")
                continue

        print(f"✓ {etiqueta}: {len(image_files)} imágenes cargadas")

    return np.array(imagenes), np.array(etiquetas)


def entrenar_modelos():
    """Entrena los modelos de clasificación con el dataset artificial."""

    # Cargar dataset
    print(f"\nCargando dataset desde: {DATASET_DIR}")
    print("=" * 70)

    X, y = cargar_dataset(DATASET_DIR)

    print(f"\n{'=' * 70}")
    print(f"Dataset cargado exitosamente:")
    print(f"  - Total imágenes: {len(X)}")
    print(f"  - Dimensión por imagen: {X[0].shape[0]} píxeles")
    print(f"  - Clases únicas: {len(np.unique(y))}")
    print(f"  - Clases: {sorted(np.unique(y))}")
    print(f"{'=' * 70}\n")

    # Normalizar los datos (escala 0-1)
    X = X / 255.0

    # Dividir en entrenamiento y test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"División del dataset:")
    print(f"  - Entrenamiento: {len(X_train)} imágenes ({len(X_train) / len(X) * 100:.1f}%)")
    print(f"  - Test: {len(X_test)} imágenes ({len(X_test) / len(X) * 100:.1f}%)")
    print()

    # 1. SVM (Support Vector Machine)
    print("=" * 70)
    print("ENTRENANDO SVM (Support Vector Machine)")
    print("=" * 70)
    svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, verbose=True)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_accuracy = accuracy_score(y_test, svm_pred)
    print(f"✓ Precisión SVM: {svm_accuracy:.4f} ({svm_accuracy * 100:.2f}%)\n")

    # 2. KNN (K-Nearest Neighbors)
    print("=" * 70)
    print("ENTRENANDO KNN (K-Nearest Neighbors)")
    print("=" * 70)
    knn_model = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
    knn_model.fit(X_train, y_train)
    knn_pred = knn_model.predict(X_test)
    knn_accuracy = accuracy_score(y_test, knn_pred)
    print(f"✓ Precisión KNN: {knn_accuracy:.4f} ({knn_accuracy * 100:.2f}%)\n")

    # 3. Random Forest
    print("=" * 70)
    print("ENTRENANDO Random Forest")
    print("=" * 70)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"✓ Precisión Random Forest: {rf_accuracy:.4f} ({rf_accuracy * 100:.2f}%)\n")

    # Guardar los modelos
    print("=" * 70)
    print("GUARDANDO MODELOS")
    print("=" * 70)

    svm_path = MODELS_DIR / 'svm_model.pkl'
    knn_path = MODELS_DIR / 'knn_model.pkl'
    rf_path = MODELS_DIR / 'rf_model.pkl'

    joblib.dump(svm_model, svm_path)
    joblib.dump(knn_model, knn_path)
    joblib.dump(rf_model, rf_path)

    print(f"✓ SVM guardado en: {svm_path}")
    print(f"✓ KNN guardado en: {knn_path}")
    print(f"✓ Random Forest guardado en: {rf_path}")
    print()

    # Mostrar reportes detallados
    print("=" * 70)
    print("REPORTE DETALLADO - SVM")
    print("=" * 70)
    print(classification_report(y_test, svm_pred, zero_division=0))

    print("\n" + "=" * 70)
    print("REPORTE DETALLADO - KNN")
    print("=" * 70)
    print(classification_report(y_test, knn_pred, zero_division=0))

    print("\n" + "=" * 70)
    print("REPORTE DETALLADO - Random Forest")
    print("=" * 70)
    print(classification_report(y_test, rf_pred, zero_division=0))

    # Resumen final
    print("\n" + "=" * 70)
    print("RESUMEN FINAL - PRECISIÓN DE MODELOS")
    print("=" * 70)

    resultados = [
        ("SVM", svm_accuracy),
        ("KNN", knn_accuracy),
        ("Random Forest", rf_accuracy)
    ]

    # Ordenar por precisión
    resultados.sort(key=lambda x: x[1], reverse=True)

    for i, (nombre, precision) in enumerate(resultados, 1):
        simbolo = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        print(f"{simbolo} {nombre:15s}: {precision:.4f} ({precision * 100:.2f}%)")

    print("=" * 70)

    # Guardar resumen en archivo de texto
    summary_file = MODELS_DIR / "resumen_entrenamiento.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("RESUMEN DE ENTRENAMIENTO DE MODELOS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Dataset: {DATASET_DIR}\n")
        f.write(f"Total imágenes: {len(X)}\n")
        f.write(f"Clases: {len(np.unique(y))}\n")
        f.write(f"Entrenamiento: {len(X_train)} imágenes\n")
        f.write(f"Test: {len(X_test)} imágenes\n\n")
        f.write("PRECISIÓN DE MODELOS:\n")
        f.write("-" * 70 + "\n")
        for nombre, precision in resultados:
            f.write(f"{nombre:15s}: {precision:.4f} ({precision * 100:.2f}%)\n")

    print(f"\n✓ Resumen guardado en: {summary_file}")


if __name__ == "__main__":
    try:
        entrenar_modelos()
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        raise