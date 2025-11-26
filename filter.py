import numpy as np

def medianFilter(img: np.ndarray, kernelSize: int = 5, paddingMode: str = 'reflect') -> np.ndarray:
    if img.ndim != 2:
        raise ValueError("Only supports 2D grayscale images.")
    if kernelSize % 2 == 0:
        raise ValueError("kernelSize must be odd.")
    
    h, w = img.shape[:2]
    result = np.zeros_like(img)
    k = kernelSize // 2
    # pad image
    paddedImg = np.pad(img, ((k, k), (k, k)), mode=paddingMode)
    # calculate
    for y in range(h):
        for x in range(w):
            region = paddedImg[y:y+kernelSize, x:x+kernelSize]
            result[y, x] = np.median(region)
    return result


def gaussianFilter(img: np.ndarray, kernelSize: int = 7, sigma: float = 1.0, paddingMode: str = 'reflect') -> np.ndarray:
    if img.ndim != 2:
        raise ValueError("Only supports 2D grayscale images.")
    if kernelSize % 2 == 0:
        raise ValueError("kernelSize must be odd.")
    if kernelSize != 2 * round(3 * sigma) + 1:
        print("Not optimal kernelSize and sigma.")

    h, w = img.shape[:2]
    result = np.zeros_like(img)
    # prepare kernel
    k = kernelSize // 2
    kernel = np.zeros((kernelSize, kernelSize), dtype=np.float32)
    for i in range(-k, k+1):
        for j in range(-k, k+1):
            kernel[i+k, j+k] = np.exp(-(i*i + j*j) / (2 * sigma * sigma)) 
    kernel /= kernel.sum() # normalize
    
    # pad image
    paddedImg = np.pad(img, pad_width=k, mode=paddingMode)
    
    # convole
    for y in range(h):
        for x in range(w):
            region = paddedImg[y:y+kernelSize, x:x+kernelSize]
            result[y, x] = np.sum(region * kernel)
    
    # clip result
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)
