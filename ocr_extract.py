import easyocr
import cv2
import numpy as np

def get_text_from_image(image_path):
    # --- STAGE 1: ADVANCED PREPROCESSING  ---
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image not found.")
        return None
    
    # 1. Grayscale Conversion
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Otsu's Thresholding (Turns image to pure Black & White)
    # This removes gray shadows and makes thin table text solid black
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 3. Sharpening (Final Edge Enhancement)
    kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
    processed = cv2.filter2D(thresh, -1, kernel)
    
    # Save the "Debug" version to show in your report
    cv2.imwrite('debug_sharpened_1.jpg', processed)
    print("Preprocessing Complete: debug_sharpened_1.jpg created.")

    # --- STAGE 2: HIGH-COVERAGE OCR  ---
    reader = easyocr.Reader(['en'], gpu=False) 
    
    # paragraph=True is CRITICAL: It groups the table rows so BERT understands them
    # detail=0 gives us a clean string of text
    text_results = reader.readtext(processed, detail=0, paragraph=True) 
    
    full_text = " ".join(text_results)
    return full_text

if __name__ == "__main__":
    # Use your Axis Bank image here
    extracted_text = get_text_from_image('medical_img_3.jpg')
    
    if extracted_text:
        with open("ocr_medical_img_3_output.txt", "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print("OCR Extraction Complete. Data saved to ocr_medical_img_3_output.txt")