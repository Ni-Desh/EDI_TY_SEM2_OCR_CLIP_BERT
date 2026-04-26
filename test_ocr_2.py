import cv2
import numpy as np
import easyocr
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# 1. Initialize the ML Vision "Eye" 
# This model uses a CNN/Transformer hybrid to "see" the raw image [cite: 46, 72]
model_id = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_id)
processor = CLIPProcessor.from_pretrained(model_id)

# 2. Initialize OCR 
reader = easyocr.Reader(['en'], gpu=False)

def detect_sensitive_visuals(image_path):
    # --- STAGE 1: INGESTION & PREPROCESSING ---
    img = cv2.imread(image_path)
    # Convert for CLIP (PIL format)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # --- STAGE 2: RAW IMAGE CLASSIFICATION (CNN/Vision) ---
    # We define "Sensitive Categories" to detect directly from pixels [cite: 47, 150]
    sensitive_labels = [
        "a bank statement", 
        "a credit card", 
        "a passport or ID card", 
        "a regular document",
        "a resume",
        "a police report or official FIR document",
        "a medical prescription or clinical note",
        "a government document with an official seal",
        "a national identity card or biometric passport"
    ]
    
    inputs = processor(text=sensitive_labels, images=pil_img, return_tensors="pt", padding=True)
    outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)
    
    # Get the highest probability visual match
    top_idx = probs.argmax().item()
    detected_visual = sensitive_labels[top_idx]
    visual_score = probs[0][top_idx].item()
    
    print(f"--- VISUAL ANALYSIS [cite: 160] ---")
    print(f"Image Type Identified As: {detected_visual}")
    print(f"Confidence Score: {visual_score:.2f}")

    # --- STAGE 3: HYBRID DECISION LOGIC ---
    is_sensitive = False
    
    # If the CNN/Vision model is very sure it's a Card or Passport, flag it [cite: 79, 153]
    if any(x in detected_visual for x in ["credit card", "passport", "bank statement","a police report or official FIR document",
        "a medical prescription or clinical note", "a government document with an official seal","a national identity card or biometric passport"]) and visual_score > 0.7:
        print(f"[ALERT] ML Vision flagged this as high-risk: {detected_visual}")
        is_sensitive = True

    # --- STAGE 4: OCR FALLBACK (Finding specific text) ---
    if not is_sensitive:
        print("Vision score low. Running OCR to double-check for hidden text...")
        # (Your existing OCR and Sharpening logic would go here)
    
    return is_sensitive

# TEST IT
detect_sensitive_visuals('medical_img_3.jpg')