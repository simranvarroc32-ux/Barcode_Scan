import cv2
import numpy as np
from pyzbar.pyzbar import decode

# --- Parameters You May Need to Tune ---

# Path to your image
IMAGE_PATH = 'image_f9c585.jpg'

# Block size for adaptive threshold. Must be an odd number.
# Increase this if the lighting is very uneven.
ADAPTIVE_THRESH_BLOCK_SIZE = 51 

# A constant subtracted from the mean. Fine-tune this (e.g., 5, 7, 9, 11).
# This is a critical value to get right.
ADAPTIVE_THRESH_C = 9

# Kernel size for morphological closing.
# (3, 3) or (5, 5) is usually good.
# This value "connects" the dots.
KERNEL_SIZE = (5, 5)

# --- End of Parameters ---


def preprocess_image(image_path):
    """
    Loads and preprocesses the image to make the dot peen QR code readable.
    """
    # 1. Load the image in grayscale
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None, None
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Apply a slight blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Apply Adaptive Thresholding
    # This is better than a simple global threshold for uneven lighting.
    # THRESH_BINARY_INV is used assuming the dots are darker than the background.
    # If the dots are lighter, use cv2.THRESH_BINARY
    try:
        thresh = cv2.adaptiveThreshold(
            blur, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, # Use THRESH_BINARY if dots are dark, THRESH_BINARY_INV if light
            ADAPTIVE_THRESH_BLOCK_SIZE, 
            ADAPTIVE_THRESH_C
        )
    except cv2.error as e:
        print(f"Error during adaptive threshold. Is ADAPTIVE_THRESH_BLOCK_SIZE odd? {e}")
        return None, None

    # 4. Morphological Closing: This is the key step!
    # It "closes" the gaps between the dots, turning them into solid blocks.
    kernel = np.ones(KERNEL_SIZE, np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Optional: Display the images to see the effect
    # cv2.imshow('Original', gray)
    # cv2.imshow('Thresholded', thresh)
    # cv2.imshow('Final Processed (for decoding)', closed)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    return closed, img


def decode_qr(processed_image, original_image):
    """
    Detects and decodes QR codes from the processed image.
    """
    if processed_image is None:
        return

    # 1. Try decoding on the processed image
    barcodes = decode(processed_image)

    # 2. If that fails, try the original grayscale image (sometimes works)
    if not barcodes:
        gray_original = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        barcodes = decode(gray_original)

    if not barcodes:
        print("---------------------------------")
        print("🛑 No QR Code detected.")
        print("Try tuning the parameters (ADAPTIVE_THRESH_BLOCK_SIZE, ADAPTIVE_THRESH_C, KERNEL_SIZE).")
        print("---------------------------------")
    else:
        print("---------------------------------")
        print(f"✅ QR Code(s) Detected!")
        print("---------------------------------")
        for barcode in barcodes:
            # Extract the data
            barcode_data = barcode.data.decode('utf-8')
            print(f"\n[Data]")
            print(barcode_data)
            
            # (Optional) Draw a box on the original image to show detection
            (x, y, w, h) = barcode.rect
            cv2.rectangle(original_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            print(f"\n[Type]: {barcode.type}")
            print(f"[Location]: x={x}, y={y}, w={w}, h={h}")

        # Show the final image with the detection box
        # cv2.imshow('Detected QR Code', original_image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()


# --- Main execution ---
if __name__ == "__main__":
    processed_img, original_img = preprocess_image(IMAGE_PATH)
    decode_qr(processed_img, original_img)