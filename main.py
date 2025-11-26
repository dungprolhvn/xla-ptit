import cv2
import numpy as np

from edgeDetector import canny, sobel
from filter import gaussianFilter, medianFilter

def resize(img: np.ndarray, scale=0.5) -> np.ndarray:
    height, width = img.shape[:2]
    resized_img = cv2.resize(img, (int(width * scale), int(height * scale)))
    return resized_img


def main():
    img = cv2.imread('sample images/eagle.jpg')
    cv2.imshow('Ảnh', img)
    cv2.waitKey(0)
    
    # Convert to grayscale
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imshow('Grayed', grayImg)
    cv2.waitKey(0)
    
    # Noise reduction using filter
    filteredImg = gaussianFilter(grayImg, 9, 1.5)
    # filteredImg = medianFilter(grayImg)
    
    # Sobel
    sobel_edge, _, _, _, _ = sobel(filteredImg, 75)
    cv2.imshow('Sobel', sobel_edge)
    cv2.waitKey(0)
    
    # Canny
    canny_edge = canny(grayImg, 30, 90)
    cv2.imshow('Canny', canny_edge)
    cv2.waitKey(0)
    

if __name__ == '__main__':
    main()