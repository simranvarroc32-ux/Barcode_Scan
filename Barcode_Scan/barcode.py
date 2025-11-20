import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2  # Still needed for preprocessing
import numpy as np
import zxingcpp as zx # Our new, all-in-one library

# --- Parameters You May Need to Tune ---
ADAPTIVE_THRESH_BLOCK_SIZE = 51
ADAPTIVE_THRESH_C = 9
KERNEL_SIZE = (5, 5)
# --- End of Parameters ---


class BarcodeReaderApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Barcode & QR Code Reader (zxing-cpp)")
        self.geometry("600x650")

        # Set appearance to system default
        ctk.set_appearance_mode("system")
        
        # --- Widgets ---
        self.title_label = ctk.CTkLabel(self, text="Barcode & QR Code Reader", font=ctk.CTkFont(size=20, weight="bold"))
        self.title_label.pack(pady=20)

        # Frame to hold the image
        self.image_frame = ctk.CTkFrame(self, width=400, height=400, fg_color="gray20")
        self.image_frame.pack()
        self.image_frame.pack_propagate(False) # Prevent frame from shrinking
        
        self.image_label = ctk.CTkLabel(self.image_frame, text="")
        self.image_label.pack(expand=True)

        self.open_button = ctk.CTkButton(self, text="Open Image", command=self.open_and_decode_image)
        self.open_button.pack(pady=20)

        self.result_label = ctk.CTkLabel(self, text="No QR/barcode found.", font=ctk.CTkFont(size=16), text_color="red")
        self.result_label.pack(pady=10)
        
        self.decoded_data_label = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=14), wraplength=550)
        self.decoded_data_label.pack(pady=10, fill="x")

    def preprocess_image(self, original_image):
        """
        Preprocesses the image for laser-etched codes.
        Takes a BGR cv2 image and returns a processed grayscale cv2 image.
        """
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        try:
            thresh = cv2.adaptiveThreshold(
                blur, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY,
                ADAPTIVE_THRESH_BLOCK_SIZE, 
                ADAPTIVE_THRESH_C
            )
        except cv2.error as e:
            print(f"Error during adaptive threshold: {e}")
            return None

        kernel = np.ones(KERNEL_SIZE, np.uint8)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        return closed


    def open_and_decode_image(self):
        # 1. Open file dialog to get path
        file_path = filedialog.askopenfilename(
            title="Open Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not file_path:
            return  # User cancelled

        # 2. Load the image with OpenCV
        # zxing-cpp expects a cv2 image array (NumPy array)
        original_cv_img = cv2.imread(file_path)
        if original_cv_img is None:
            self.result_label.configure(text="Error: Could not load image.", text_color="red")
            return
            
        # 3. Load image for GUI display
        try:
            # Convert from BGR (cv2 default) to RGB (PIL default)
            rgb_image = cv2.cvtColor(original_cv_img, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            ctk_image = ctk.CTkImage(pil_image, size=(400, 400))
            self.image_label.configure(image=ctk_image, text="")
        except Exception as e:
            self.image_label.configure(image=None, text="Error: Could not display image.")

        # 4. Try decoding the PROCESSED image first (for laser marks)
        print("Attempt 1: Decoding processed image (for laser)...")
        processed_cv_img = self.preprocess_image(original_cv_img)
        barcodes = []
        if processed_cv_img is not None:
            # zxing-cpp returns a list of Barcode objects
            barcodes = zx.read_barcodes(processed_cv_img) 

        # 5. If that fails, try decoding the ORIGINAL image (for stickers)
        if not barcodes:
            print("Attempt 2: Processed image failed, trying original image (for stickers)...")
            barcodes = zx.read_barcodes(original_cv_img)

        # 6. Update GUI with results
        if barcodes:
            self.result_label.configure(text="✅ QR Code Detected!", text_color="green")
            
            all_data = ""
            for barcode in barcodes:
                all_data += barcode.text + "\n"
            
            self.decoded_data_label.configure(text=all_data)
            print(f"Decoded Data: {all_data}")
            
        else:
            self.result_label.configure(text="❌ No QR/barcode found.", text_color="red")
            self.decoded_data_label.configure(text="")
            print("No barcode found on either processed or original image.")


if __name__ == "__main__":
    app = BarcodeReaderApp()
    app.mainloop()