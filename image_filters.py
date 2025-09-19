# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
import cv2
import numpy as np

def gray_scale(image):
    """Convierte la imagen a escala de grises."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
def hsv_filter(image):
    """Aplica filtro HSV"""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
def gaussian_blur(image, kernel_size=(5, 5)):
    """Aplica desenfoque gaussiano."""
    return cv2.GaussianBlur(image, kernel_size, 0)
def invert_colors(image):
    """Invierte los colores de la imagen."""
    return cv2.bitwise_not(image)
def otsu_threshold(image):
    """Aplica umbralización OTSU."""
    _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh
def threshold_binary(image, thresh_value=128):
    """Aplica umbralización binaria."""
    _, thresh = cv2.threshold(image, thresh_value, 255, cv2.THRESH_BINARY)
    return thresh

# Funciones con el objetivo de eliminar ruido y contornos muy grandes, no eliminan las letras
"""
El último cambio efectuado ha sido pasar de cambiar solo el pixel i a toda la cadena, 
hay que testear performance en cuanto a resultados porque creo que no es buena. Por lo
poco que he mirado, cambiar toda la cadena en una de las dos funciones es mejor que en 
ninguna, pero hacerlo en las dos es peor. A lo mejor se puede hacer en las dos pero 
bajando la 'width'. Si alguien testea godete jeje.
"""
def cleaner(image, width = 21):
    """
    Mejora los contrnos de una imagen binaria eliminando cadenas blancas sucesivas 
    que exceden la anchura especificada en el parámetro 'width'.
    """
    # Llamamos a las funciones de limpieza por separado
    final = clean_rows(image, width)
    transformer = clean_columns(image, width)

    # Unimos los resultados con quedandonos con todos los pixeles blancos de ambas imagenes   
    final = cv2.bitwise_or(final, transformer)
    return final
def clean_rows(image, width = 21):
    """
    Explora la imagen por filas, eliminando cadenas de pixeles blancos de más 
    de 'width' de largo.
    """
    # Seteamos una copia de la imagen original y los valores que usaremos durante toda la función
    result = image.copy()
    lenght = len(image[0])
    start = int(width/2)
    finish = lenght - start - 1

    # Creamos un bucle que explora la imagen fila a fila comprobando si hay cadenas de pixeles
    for row in range(len(image)):
        for i in range(start, finish):
            if image[row][i] == 255:
                first = i - start
                last = i + start
                correct = True
                for j in range(first, last):
                    if image[row][j] != 255: # Si un pixel de la cadena es negro no cambiamos la cadena
                        correct = False
                        break
                if correct: # Si ningun pixel era negro, se cambia la cadena 
                    # result[row][i] = 0
                    for j in range(first, last): 
                        result[row][j] = 0
    return result
def clean_columns(image, width = 21):
    """
    Explora la imagen por columnas, eliminando cadenas de pixeles blancos de más 
    de 'width' de largo.
    """
    # Seteamos una copia de la imagen original y los valores que usaremos durante toda la función
    result = image.copy()
    lenght = len(image)
    start = int(width/2)
    finish = lenght - start - 1

    # Creamos un bucle que explora la imagen columna a columna comprobando si hay cadenas de pixeles
    for column in range(len(image[0])):
        for i in range(start, finish):
            if image[i][column] == 255:
                first = i - start
                last = i + start
                correct = True
                for j in range(first, last):
                    if image[j][column] != 255: # Si un pixel de la cadena es negro no cambiamos la cadena
                        correct = False
                        break
                if correct: # Si ningun pixel era negro, se cambia la cadena 
                    # result[i][column] = 0
                    for j in range(first, last):
                        result[j][column] = 0
    return result

# Funciones con filtros geometricos basicos que encuentran las matriculas
def encontrar_matricula(img):
    # Buscar contornos
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    mejor_rect = None
    mejor_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0

        # Filtros típicos para una matrícula (ajusta según tus imágenes)
        if 2 < aspect_ratio < 6 and area > mejor_area:
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

            if len(approx) == 4:
                mejor_area = area
                mejor_rect = (x, y, w, h)

    # Dibujar el rectángulo encontrado
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if mejor_rect:
        x, y, w, h = mejor_rect
        cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Mostrar resultados
    print(mejor_area)
    cv2.namedWindow("Posible matricula", cv2.WINDOW_NORMAL)
    cv2.imshow("Posible matricula", img_color)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return mejor_rect
# def encontrar_matricula(path_imagen): # Esta es antes de intentar mejorarla, BASELINE
#     # Cargar la imagen binaria
#     img = cv2.imread(path_imagen, cv2.IMREAD_GRAYSCALE)

#     # Asegurarse de que es binaria (si no lo está, aplicar threshold)
#     _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

#     # Buscar contornos
#     contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

#     mejor_rect = None
#     mejor_area = 0

#     for cnt in contours:
#         x, y, w, h = cv2.boundingRect(cnt)
#         area = w * h
#         aspect_ratio = w / float(h) if h > 0 else 0

#         # Filtros típicos para una matrícula (ajusta según tus imágenes)
#         if 2 < aspect_ratio < 6 and 1000 < area < 50000:
#             if area > mejor_area:  # Nos quedamos con la más grande
#                 mejor_area = area
#                 mejor_rect = (x, y, w, h)

#     # Dibujar el rectángulo encontrado
#     img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#     if mejor_rect:
#         x, y, w, h = mejor_rect
#         cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)

#     # Mostrar resultados
#     cv2.imshow("Posible matricula", img_color)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

#     return mejor_rect