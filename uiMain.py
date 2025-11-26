import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import os

from edgeDetector import canny, sobel
from filter import gaussianFilter, medianFilter


class EdgeDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Công cụ phát hiện biên ảnh")
        self.root.geometry("600x700")
        self.root.resizable(False, False)
        
        # Variables
        self.image_path = tk.StringVar()
        self.filter_type = tk.StringVar(value="gaussian")
        self.algorithm_type = tk.StringVar(value="canny")
        self.threshold_value = tk.IntVar(value=100)
        self.low_threshold = tk.IntVar(value=50)
        self.high_threshold = tk.IntVar(value=150)
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        # Main container with padding
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="Tool phát hiện biên ảnh", 
                                font=("Arial", 18, "bold"))
        title_label.pack(pady=(0, 20))
        
        # Image Selection Section
        image_frame = ttk.LabelFrame(main_frame, text="Chọn ảnh", padding="10")
        image_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(image_frame, text="Ảnh đã chọn:").grid(row=0, column=0, sticky=tk.W, pady=5)
        image_entry = ttk.Entry(image_frame, textvariable=self.image_path, width=40, state="readonly")
        image_entry.grid(row=0, column=1, padx=5, pady=5)
        
        browse_btn = ttk.Button(image_frame, text="Duyệt", command=self.browse_image)
        browse_btn.grid(row=0, column=2, padx=5, pady=5)
        
        # Filter Selection Section
        filter_frame = ttk.LabelFrame(main_frame, text="Chọn bộ lọc", padding="10")
        filter_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Radiobutton(filter_frame, text="Bộ lọc Gaussian", variable=self.filter_type, 
                       value="gaussian").pack(anchor=tk.W, pady=2)
        ttk.Radiobutton(filter_frame, text="Bộ lọc Median", variable=self.filter_type, 
                       value="median").pack(anchor=tk.W, pady=2)
        
        # Algorithm Selection Section
        algo_frame = ttk.LabelFrame(main_frame, text="Chọn thuật toán", padding="10")
        algo_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Radiobutton(algo_frame, text="Canny", variable=self.algorithm_type, 
                       value="canny", command=self.update_threshold_ui).pack(anchor=tk.W, pady=2)
        ttk.Radiobutton(algo_frame, text="Sobel", variable=self.algorithm_type, 
                       value="sobel", command=self.update_threshold_ui).pack(anchor=tk.W, pady=2)
        
        # Threshold Section
        self.threshold_frame = ttk.LabelFrame(main_frame, text="Chọn ngưỡng", padding="10")
        self.threshold_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Canny thresholds (shown by default)
        self.canny_threshold_frame = ttk.Frame(self.threshold_frame)
        self.canny_threshold_frame.pack(fill=tk.X)
        
        ttk.Label(self.canny_threshold_frame, text="Low Threshold:").grid(row=0, column=0, sticky=tk.W, pady=5)
        low_threshold_spinbox = ttk.Spinbox(self.canny_threshold_frame, from_=0, to=255, 
                                           textvariable=self.low_threshold, width=10)
        low_threshold_spinbox.grid(row=0, column=1, padx=10, pady=5)
        
        ttk.Label(self.canny_threshold_frame, text="High Threshold:").grid(row=1, column=0, sticky=tk.W, pady=5)
        high_threshold_spinbox = ttk.Spinbox(self.canny_threshold_frame, from_=0, to=255, 
                                            textvariable=self.high_threshold, width=10)
        high_threshold_spinbox.grid(row=1, column=1, padx=10, pady=5)
        
        # Sobel threshold (initially hidden)
        self.sobel_threshold_frame = ttk.Frame(self.threshold_frame)
        
        ttk.Label(self.sobel_threshold_frame, text="Threshold:").grid(row=0, column=0, sticky=tk.W, pady=5)
        threshold_spinbox = ttk.Spinbox(self.sobel_threshold_frame, from_=0, to=255, 
                                       textvariable=self.threshold_value, width=10)
        threshold_spinbox.grid(row=0, column=1, padx=10, pady=5)
        
        # Process Button
        process_btn = ttk.Button(main_frame, text="Tìm biên", command=self.process_image)
        process_btn.pack(pady=20, ipadx=20, ipady=10)
        
        # Status Label
        self.status_label = ttk.Label(main_frame, text="Please select an image to begin", 
                                     foreground="gray")
        self.status_label.pack()
        
    def update_threshold_ui(self):
        """Update threshold UI based on selected algorithm"""
        if self.algorithm_type.get() == "canny":
            self.sobel_threshold_frame.pack_forget()
            self.canny_threshold_frame.pack(fill=tk.X)
        else:
            self.canny_threshold_frame.pack_forget()
            self.sobel_threshold_frame.pack(fill=tk.X)
    
    def browse_image(self):
        """Open file dialog to select an image"""
        initial_dir = os.path.join(os.getcwd(), "sample images")
        if not os.path.exists(initial_dir):
            initial_dir = os.getcwd()
            
        filename = filedialog.askopenfilename(
            initialdir=initial_dir,
            title="Select an Image",
            filetypes=(("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*"))
        )
        
        if filename:
            self.image_path.set(filename)
            self.status_label.config(text=f"Image selected: {os.path.basename(filename)}", 
                                   foreground="green")
    
    def process_image(self):
        """Process the selected image with chosen algorithm and filter"""
        if not self.image_path.get():
            self.status_label.config(text="Please select an image first!", foreground="red")
            return
        
        try:
            self.status_label.config(text="Processing...", foreground="blue")
            self.root.update()
            
            # Read image
            img = cv2.imread(self.image_path.get())
            if img is None:
                raise ValueError("Could not read image")
            
            # Convert to grayscale
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Apply filter
            if self.filter_type.get() == "gaussian":
                filtered_img = gaussianFilter(gray_img, 9, 1.5)
            else:
                filtered_img = medianFilter(gray_img, 5)
            
            # Apply edge detection
            if self.algorithm_type.get() == "sobel":
                result, _, _, _, _ = sobel(filtered_img, self.threshold_value.get())
                title = f"Sobel Edge Detection (Threshold: {self.threshold_value.get()})"
            else:
                result = canny(filtered_img, self.low_threshold.get(), self.high_threshold.get())
                title = f"Canny Edge Detection (Low: {self.low_threshold.get()}, High: {self.high_threshold.get()})"
            
            # Display result
            self.display_result(result, title)
            self.status_label.config(text="Processing complete!", foreground="green")
            
        except Exception as e:
            self.status_label.config(text=f"Error: {str(e)}", foreground="red")
    
    def display_result(self, image, title):
        """Display the result image in a new window"""
        result_window = tk.Toplevel(self.root)
        result_window.title(title)
        
        # Resize image if too large
        h, w = image.shape[:2]
        max_size = 800
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        # Convert to PIL Image
        image_pil = Image.fromarray(image)
        image_tk = ImageTk.PhotoImage(image_pil)
        
        # Display in label
        label = ttk.Label(result_window, image=image_tk)
        label.image = image_tk  # Keep a reference
        label.pack(padx=10, pady=10)
        
        # Save button
        save_btn = ttk.Button(result_window, text="Lưu ảnh", 
                             command=lambda: self.save_image(image))
        save_btn.pack(pady=10)


    def save_image(self, image):
        """Save the processed image"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=(("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*"))
        )
        if filename:
            cv2.imwrite(filename, image)
            self.status_label.config(text=f"Image saved to {os.path.basename(filename)}", 
                                   foreground="green")


def main():
    root = tk.Tk()
    app = EdgeDetectorApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
