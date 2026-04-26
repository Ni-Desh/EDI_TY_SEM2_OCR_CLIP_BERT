import cv2
import easyocr
import numpy as np
import re

def universal_preprocessing(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    height, width = img.shape[:2]
    img = cv2.resize(img, (width*2, height*2), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Improves contrast for blurry images
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contrast_img = clahe.apply(gray)
    
    filtered = cv2.bilateralFilter(contrast_img, 9, 75, 75)
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    return thresh

def universal_pii_scanner(text):
    print("\n" + "="*70)
    print("                UNIVERSAL PII SCANNER (REGEX ENGINE)")
    print("="*70)
    
    findings = {}

    # 1. SSN (XXX-XX-XXXX)
    findings['SSNs'] = re.findall(r'\b\d{3}-\d{2}-\d{4}\b', text)

    # 2. Credit Cards (16 digits or 4-4-4-4)
    findings['Credit Cards'] = re.findall(r'\b(?:\d[ -]*?){13,16}\b', text)

    # 3. Emails
    findings['Emails'] = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)

    # 4. Phone Numbers
    findings['Phones'] = re.findall(r'\b(?:\+?\d{1,3}[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b', text)

    # 5. URLs
    findings['URLs'] = re.findall(r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+', text)

    # 6. Physical Addresses (Detecting common street suffixes and PIN codes)
    findings['Addresses'] = re.findall(r'\d{1,5}\s\w+.\s(?:\w+\s){0,3}(?:STREET|ST|AVE|ROAD|RD|LANE|LN|BLVD|DR|PIN[:\s]*\d{6})', text, re.IGNORECASE)

    # 7. Names/Companies (Looking for Title Case patterns)
    # This is a basic regex for Member 4 to improve later with ML
    findings['Names/Companies'] = re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b', text)

    any_found = False
    for category, items in findings.items():
        unique_items = list(set(items))
        if unique_items:
            any_found = True
            print(f"[!] {category: <20}: {unique_items}")
    
    if not any_found:
        print("RESULT: No standard PII patterns detected.")
    print("="*70)

# --- EXECUTION ---
reader = easyocr.Reader(['en'], gpu=False)
image_file = 'resume_1.jpg' 

processed_img = universal_preprocessing(image_file)
if processed_img is not None:
    # paragraph=True is better for Addresses and Names
    results = reader.readtext(processed_img, paragraph=True)

    print("\n--- TEXT EXTRACTION ---")
    full_text_blob = ""
    
    # FIXED LOOP: Only unpacking 2 values (bbox and text) because paragraph=True
    for (bbox, text) in results:
        print(f"-> {text}")
        full_text_blob += " " + text
    
    universal_pii_scanner(full_text_blob)
else:
    print("Error: Image not found.")