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
