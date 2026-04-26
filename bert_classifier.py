from transformers import pipeline

def classify_document_intent(file_path):
    # 1. Load Text (Mixed case for BERT's contextual 'attention')
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            if len(raw_text.split()) < 5:
                print("Error: OCR text is too short for meaningful analysis.")
                return
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        return

    # 2. Initialize Model
    print(f"BERT is performing Deep Semantic Analysis...")
    # This model uses 'Entailment' to see if the text 'proves' a category
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    
    # 3. Refined Global Labels
    # We use very distinct labels to prevent 'probability leakage'
    candidate_labels = [
    "private financial banking record", 
    "official personal identity document",
    "official criminal legal police report",  # For the FIR images
    "confidential patient medical prescription",           # For the Medical images
    "professional resume", 
    "general public information"
]
    
    result = classifier(raw_text, candidate_labels)
    
    # We look at the top choice and the second choice
    top_label = result['labels'][0]
    score = result['scores'][0]
    second_label = result['labels'][1]

    # --- 4. SEMANTIC POLICY ENGINE (No Regex) ---
    print(f"\n--- SEMANTIC ANALYSIS RESULTS ---")
    print(f"Top Classification: {top_label} ({score:.2f})")
    print(f"Secondary Guess: {second_label}")

    # POLICY: High-sensitivity categories trigger if they are the #1 choice
    # We don't need a high score because the model has already 'ranked' it highest
    sensitive_categories = [
    "private financial banking record", 
    "official personal identity document",
    "official criminal legal police report",
    "confidential patient medical prescription",
    "official government identity card or passport"
]

    if top_label in sensitive_categories:
        print("-" * 50)
        print(f"[ALERT] HIGH RISK: {top_label.upper()} IDENTIFIED")
        print("Reason: Semantic intent matches protected data category.")
        print("-" * 50)
    else:
        print("Status: Low Risk / Cleared.")

if __name__ == "__main__":
    # Test on your Axis Bank or Handwriting OCR output
    classify_document_intent("ocr_medical_img_2_output.txt")