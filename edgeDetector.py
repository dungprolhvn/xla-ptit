from cv2 import magnitude
import numpy as np

from filter import gaussianFilter

def sobel(img: np.ndarray, threshold: int = 100) -> np.ndarray:
    if img.ndim != 2:
        raise ValueError("Sobel operator requires a 2D grayscale image.")

    Sx = np.array([[-1, 0,  1],
                   [-2, 0,  2],
                   [-1, 0,  1]], dtype=np.float32)

    Sy = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)

    h, w = img.shape[:2]
    k = 1              

    padded = np.pad(img, ((k, k), (k, k)), mode='reflect')
    # horizontal derivative
    Gx = np.zeros((h, w), dtype=np.float32)
    # vertical derivative
    Gy = np.zeros((h, w), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            region = padded[y:y+3, x:x+3]
            Gx[y, x] = np.sum(region * Sx)
            Gy[y, x] = np.sum(region * Sy)

    # compute gradient magnitude
    magnitude = np.sqrt(Gx**2 + Gy**2)

    # threshold to get binary edge map
    edges = np.where(magnitude > threshold, 255, 0).astype(np.uint8)

    return edges, Gx, Gy, magnitude, np.arctan2(Gy, Gx)


def canny(img: np.ndarray, lowThreshold: int = 50, highThreshold: int = 150) -> np.ndarray:
    h, w = img.shape[:2]
    # 1. noise reduction using gaussian filter
    img = gaussianFilter(img)
    # 2. compute gradient (sobel)
    _, Gx, Gy, magnitude, angle = sobel(img, 50)
    
    # 3. non-maximum suppression
    nms = np.zeros_like(magnitude)
    angle = angle * 180.0 / np.pi  # convert to degrees
    angle[angle < 0] += 180  # normalize to 0-180
    
    for i in range(1, h-1):
        for j in range(1, w-1):
            q = 255
            r = 255
            
            # angle 0 (horizontal edge)
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            # angle 45
            elif 22.5 <= angle[i, j] < 67.5:
                q = magnitude[i+1, j-1]
                r = magnitude[i-1, j+1]
            # angle 90 (vertical edge)
            elif 67.5 <= angle[i, j] < 112.5:
                q = magnitude[i+1, j]
                r = magnitude[i-1, j]
            # angle 135
            elif 112.5 <= angle[i, j] < 157.5:
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]
            
            # suppress if not local maximum
            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                nms[i, j] = magnitude[i, j]
            else:
                nms[i, j] = 0
    
    # 4. double threshold
    strong = 255
    weak = 75
    edges = np.zeros_like(nms, dtype=np.uint8)
    
    strong_i, strong_j = np.where(nms >= highThreshold) # arrays of coordinate of strong edge pixel
    weak_i, weak_j = np.where((nms >= lowThreshold) & (nms < highThreshold)) # arrays of coordinate of weak edge pixel
    
    edges[strong_i, strong_j] = strong
    edges[weak_i, weak_j] = weak
    
    # 5. hysteresis - keep weak edge connected to strong edge
    for i in range(1, h-1):
        for j in range(1, w-1):
            if edges[i, j] == weak:
                # check 8-connected neighbors
                if ((edges[i+1, j-1] == strong) or (edges[i+1, j] == strong) or 
                    (edges[i+1, j+1] == strong) or (edges[i, j-1] == strong) or 
                    (edges[i, j+1] == strong) or (edges[i-1, j-1] == strong) or 
                    (edges[i-1, j] == strong) or (edges[i-1, j+1] == strong)):
                    edges[i, j] = strong
                else:
                    edges[i, j] = 0
    
    return edges
    