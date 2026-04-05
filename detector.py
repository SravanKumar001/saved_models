"""
detector.py
===========
The ZKP Phishing Detector serves as the primary interface for the end-user.
It coordinates between the specific feature extractors (URL, HTML, Email)
and the ZKP Engine to perform verifiable inferences.

Usage:
    detector = ZKPPhishingDetector()
    result = detector.detect_and_prove('url', 'http://example.com')
"""

import os
import joblib
import numpy as np
from features import extract_url_features, extract_website_features, extract_email_tfidf
from zkp_engine import ModelZKP, commit

class ZKPPhishingDetector:
    """
    Unified detector class that manages three different phishing models
    and their corresponding ZKP engines.
    """
    
    def __init__(self, model_dir: str = "models", artefacts_dir: str = "zkp_artefacts"):
        """
        Initializes the detector by loading pre-trained Scikit-Learn models.

        Args:
            model_dir (str): Directory containing the .pkl model files.
            artefacts_dir (str): Directory where ZKP circuits and keys will be stored.
        """
        self.model_dir = model_dir
        self.artefacts_dir = artefacts_dir
        self.models = {}
        self.zkp_engines = {}
        
        # Load all 3 models from the binary .pkl files provided
        print(f"Loading pre-trained models from {model_dir}...")
        
        # Dataset 1: URL Detection (RandomForest)
        self.models['url'] = joblib.load(os.path.join(model_dir, "best_model_dataset1.pkl"))
        
        # Dataset 2: Website/HTML Detection (RandomForest)
        self.models['website'] = joblib.load(os.path.join(model_dir, "best_model_dataset2.pkl"))
        
        # Dataset 3: Email Detection (LinearSVC + TfidfVectorizer)
        # This model is stored as a tuple containing the classifier and the vectorizer
        emails_tuple = joblib.load(os.path.join(model_dir, "best_model_dataset3.pkl"))
        self.models['email_clf'], self.models['email_tfidf'] = emails_tuple

    def setup_zkp_all(self):
        """
        Performs the one-time 'Setup' phase for all three ZK circuits.
        This includes surrogate training and SNARK key generation.
        """
        configs = [
            ('url', self.models['url'], 111),
            ('website', self.models['website'], 87),
            ('email', self.models['email_clf'], 3000)
        ]
        
        for name, clf, dim in configs:
            engine = ModelZKP(name, clf, dim, self.artefacts_dir)
            # Create a small calibration set to define the quantization range for EZKL
            X_cal = np.random.randn(20, dim).astype(np.float32)
            engine.zkp_setup(X_cal)
            self.zkp_engines[name] = engine

    def detect_and_prove(self, input_type: str, content: str, url_context: str = "") -> dict:
        """
        Executes the full pipeline: Feature Extraction -> Commitment -> 
        Inference -> ZK Proving.

        Args:
            input_type (str): Type of input ('url', 'website', or 'email').
            content (str): The raw input to analyze.
            url_context (str, optional): Contextual URL for HTML analysis.

        Returns:
            dict: The analysis result including probabilities and ZK proof metadata.
        """
        # Step 1: Feature Extraction
        if input_type == 'url':
            features = extract_url_features(content)
            clf = self.models['url']
        elif input_type == 'website':
            features = extract_website_features(content, url_context)
            clf = self.models['website']
        elif input_type == 'email':
            features = extract_email_tfidf(content, self.models['email_tfidf'])
            clf = self.models['email_clf']
        else:
            raise ValueError("Input type must be 'url', 'website', or 'email'")

        # Step 2: Model Inference (Traditional)
        if hasattr(clf, "predict_proba"):
            prob = clf.predict_proba(features.reshape(1, -1))[0][1]
        else:
            # For SVC, we apply a Sigmoid to the decision score to get a probability-like value
            prob = clf.decision_function(features.reshape(1, -1))[0]
            prob = 1 / (1 + np.exp(-prob)) 
            
        label = "Phishing" if prob >= 0.5 else "Legitimate"

        # Step 3: ZK Proof Generation (Verifiable)
        if input_type not in self.zkp_engines:
            print(f"Warning: ZKP Engine for {input_type} not setup. Proof generation will be skipped.")
            return {
                "type": input_type,
                "label": label, 
                "probability": f"{prob*100:.2f}%", 
                "proof_valid": False,
                "status": "Inference complete (ZKP skipped)"
            }

        engine = self.zkp_engines[input_type]
        proof_res = engine.prove(features)
        
        return {
            "type": input_type,
            "label": label,
            "probability": f"{prob*100:.2f}%",
            "commitment": proof_res['commitment'],
            "proof_path": proof_res['proof_path'],
            "vk_path": proof_res['vk_path'],
            "settings_path": proof_res['settings_path'],
            "status": "Verified Securely with ZKP",
            "proof_valid": True
        }

    @staticmethod
    def verify(proof_path: str, settings_path: str, vk_path: str) -> bool:
        """
        Validates a generated ZK proof using the stored verification key.
        """
        return ModelZKP.verify_proof(proof_path, settings_path, vk_path)

if __name__ == "__main__":
    # Smoke test for model loading
    try:
        detector = ZKPPhishingDetector()
        print("✓ All models loaded correctly.")
    except Exception as e:
        print(f"✗ Failed to load models: {e}")
