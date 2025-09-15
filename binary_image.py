# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
from image_filters import gray_scale, gaussian_blur, otsu_threshold, threshold_binary, invert_colors, hsv_filter
import cv2
import numpy as np


def binarise(original_image):
    """
    Binariza una imagen aplicando filtros HSV, desenfoque gaussiano,
    umbralización OTSU e inversión de colores.
    """
    # Convertir a HSV y extraer el canal de valor (V)
    hsv_image = hsv_filter(original_image)
    hsv_channel = hsv_image[:, :, 2]  # Canal V (brillo)

    # Aplicar desenfoque gaussiano
    blurred_image = gaussian_blur(hsv_channel, (5, 5))

    # Aplicar umbralización OTSU
    threshold_image = otsu_threshold(blurred_image)

    # Invertir colores
    result_image = invert_colors(threshold_image)

    # seguramente debamos crear un filtro morfologico para limpiar la imagen o rellenar los blancos o algo asi
    #result_image =

    return result_image