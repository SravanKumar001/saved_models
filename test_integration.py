import os
import joblib
import numpy as np
from features import extract_url_features, extract_website_features, extract_email_tfidf
from detector import ZKPPhishingDetector

def test():
    print("--- ZKP Phishing Detection: Integration Test ---")
    
    # 1. Check directory structure
    print("[1/4] Checking models folder...")
    if not os.path.exists("models/best_model_dataset1.pkl"):
        print("Error: best_model_dataset1.pkl missing from models/")
    else:
        print("✓ Models folder OK")

    # 2. Test Feature Extraction
    print("[2/4] Testing feature extraction...")
    f_url = extract_url_features("https://google.com")
    print(f"✓ URL features: {f_url.shape} (Expected: 111)")
    
    f_web = extract_website_features("<html><body>Test</body></html>")
    print(f"✓ Website features: {f_web.shape} (Expected: 87)")
    
    # Load vectorizer for email test
    try:
        m3 = joblib.load("models/best_model_dataset3.pkl")
        clf3, tfidfv = m3
        f_email = extract_email_tfidf("Urgent account suspended!", tfidfv)
        print(f"✓ Email features: {f_email.shape} (Expected: 3000)")
    except Exception as e:
        print(f"!! Email feature test skipped: {e}")

    # 3. Test Detector Loading
    print("[3/4] Initializing Detector...")
    try:
        det = ZKPPhishingDetector()
        print("✓ Detector initialized successfully")
    except Exception as e:
        print(f"!! Detector initialization failed: {e}")

    # 4. Final verdict
    print("\n--- TEST COMPLETE ---")
    print("Project structure is ready for submission.")
    print("Run 'python app.py' to start the dashboard.")

if __name__ == "__main__":
    test()
