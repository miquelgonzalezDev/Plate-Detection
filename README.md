# Psiv2-Plate
Reto matriculas

# Psiv2-Plate — Detector de matrículas

Proyecto para detectar matrículas en imágenes/vídeo y reconocer su texto mediante un pipeline: detección (YOLO) → preprocesado y binarización → segmentación de caracteres → OCR.

Carpeta de trabajo principal: Version_3_1

## Requisitos

Dependencias principales:
- ultralytics (YOLO)
- opencv-python
- numpy, scipy
- scikit-image, imutils
- torch, torchvision (requerido por EasyOCR)
- easyocr
- matplotlib, pandas, tqdm

Los pesos del detector están en: Version_3_1\YOLO\best.pt (incluido). También hay yolov8n.pt como base.

## Cómo probar el detector

1) Ejecutar el punto de entrada
- python Version_3_1\main.py

2) Elegir el modo de reconocimiento
- 1. OCR (EasyOCR)
- 2. SVM (Support Vector Machine)
- 3. KNN (K-Nearest Neighbors)
- 4. Random Forest

    Si eliges modelos sklearn (SVM/KNN/RF):
    - Genera primero los modelos:
        - python Version_3_1\models\create_models.py
    - Se guardarán en Version_3_1\models\modelos_entrenados\ como {svm|knn|rf}_model.pkl. Después vuelve a ejecutar main.py y elige el modelo deseado.

3) Configurar la ruta de la imagen si es necesario
- En Version_3_1/main.py, al final, ajusta la variable:
  - image_path = PROJECT_ROOT / "fotos2" / "20251009_175540.jpg"
- Cambia esa ruta a tu imagen de prueba o coloca tus imágenes en la carpeta indicada.
- results/ se guarda en Version_3_1\results con sufijo _caracteres.jpg y panel de visualización.

Notas:
- Los pesos YOLO están en Version_3_1\YOLO\best.pt.
- Si EasyOCR tarda la primera vez es normal (descarga de modelos).

## Pipeline del proyecto y archivos implicados

1) Detección de matrículas (YOLOv8)
  - Version_3_1\YOLO\best.pt: pesos del detector entrenado.
  - Version_3_1\platefinder.py: inferencia YOLO y obtención de bounding boxes.

2) Preprocesado y binarización
  - Version_3_1\image_filters.py: filtros (blur, equalización, morfología, etc.).
  - Version_3_1\binary_image.py: umbralización/binarización y normalización del ROI.

3) Segmentación de caracteres
  - Version_3_1\segmentation.py: segmentación (componentes conectados, proyecciones, limpieza).

4) Reconocimiento de texto (OCR o sklearn)
  - EasyOCR:
    - Version_3_1\OCR\easyocr.py: todo lo relacionado con EasyOCR.
  - Modelos sklearn (SVM/KNN/RF):
    - Version_3_1\models\create_models.py: entrena y guarda {svm|knn|rf}_model.pkl.

## Estructura

- Version_3_1/
  - YOLO/ (pesos del detector)
  - OCR/ (wrapper de EasyOCR)
  - results/, reports/ (salidas)
  - prueba_preocr*/ (comprobación de la segmentación)
  - models/ (utilidades de datos/modelos)
  - main.py (para correr el detector entero)

  ## Historial de trabajo (resumen del Diario)

- 19/09 - Cristian:
  - Mejora de binarización y búsqueda de contornos para reducir ruido.
  - Primera función de búsqueda de matrículas; baseline conservado para comparación.
- 21/09 - Adri:
  - Preparación de dataset (split train/test) y etiquetado con labelImg.
  - Primer entrenamiento YOLO y generación de best.pt; ajustes de rutas relativas.
- 23/09 - Miquel:
  - Función en probar_imagen.py para guardar coordenadas de matrículas en JSON.
  - Primeras funciones de segmentación (pendientes por separación irregular de caracteres).
- 24/09 - Miquel:
  - Arreglo de segmentación; notas sobre corrección de perspectiva/uso de YOLO para segmentar.
  - Propuesta de proceso main lineal; referencia a creación de JSONs.
- 26/09 - Equipo:
  - Criterio de aspect ratio añadido a segmentación.
- 04/10 - Cristian:
  - Versiones 1.0 y 2.0; refactor a pipeline alrededor de main.py.
  - Conversión de “probar imagen” a función y mejoras de segmentación.
  - Eliminación de JSONs intermedios en favor de un pipeline directo.
- 06–07/10 - Miquel:
  - Implementación de OCR con EasyOCR y versión 3.0.
  - FullMain para procesar todas las imágenes; guardado de salidas por matrícula.
  - Cambio de tamaño de recortes a 100×50 (mejora notable en OCR).
  - Pendiente: función de test y modelos clásicos (SVM/otros).
- 08/10 - Miquel:
  - Generación de dataset artificial (charactersplate) y entrenamiento de SVM/KNN/RF (create_models.py).
  - main permite elegir EasyOCR o modelos entrenados; tamaño de segmentos 22×36.
- 08/10 - Adri:
  - Creación de license_plate_truth y validación para OCR y los 3 modelos.
- 09/10 - Cristian:
  - Versión 3.1; main.py unifica opciones de modelo y añade verbose.
  - Limpieza de logs, parámetro size en segmentación según modelo, cronómetro.
  - Plan para eliminar FullMain, devolver predicciones desde main y cargar modelos fuera.
- 09/10 - Miquel:
  - OCR directo sobre la matrícula completa sin segmentación de caracteres.