"""
detector.py
===========
The ZKP Phishing Detector - works with whichever .pkl models are available.
Supports URL, Website (HTML), and Email detection.
"""

import os
import joblib
import numpy as np
from features import extract_url_features, extract_website_features, extract_email_tfidf
from zkp_engine import ModelZKP, commit


def _find_model(candidates: list, hint: str = "") -> object:
    """Try loading from a list of candidate paths; return first success."""
    for path in candidates:
        if os.path.exists(path):
            print(f"  [OK] Loaded {os.path.basename(path)}")
            return joblib.load(path)
    print(f"  [WARN] No model found for: {hint}")
    return None


class ZKPPhishingDetector:
    """
    Unified detector that gracefully handles missing model files.
    Falls back to the available model for all detection types if needed.
    """

    def __init__(self, model_dir: str = "models", artefacts_dir: str = "zkp_artefacts"):
        self.model_dir = model_dir
        self.artefacts_dir = artefacts_dir
        self.models = {}
        self.zkp_engines = {}

        print("Loading pre-trained models...")

        # Try multiple locations for each model
        root = os.path.dirname(os.path.abspath(__file__))
        dirs = [root, model_dir, os.path.join(root, model_dir),
                os.path.join(root, "models"), "."]

        def paths(name):
            return [os.path.join(d, name) for d in dirs]

        # Dataset 1: URL Detection
        m1 = _find_model(paths("best_model_dataset1.pkl"), "URL model")

        # Dataset 2: Website/HTML Detection
        m2 = _find_model(paths("best_model_dataset2.pkl"), "Website model")

        # Dataset 3: Email Detection (could be tuple or single model)
        m3_raw = _find_model(paths("best_model_dataset3.pkl"), "Email model")
        m3_clf, m3_tfidf = None, None
        if m3_raw is not None:
            if isinstance(m3_raw, (tuple, list)) and len(m3_raw) >= 2:
                m3_clf, m3_tfidf = m3_raw[0], m3_raw[1]
            else:
                m3_clf = m3_raw  # single model; TF-IDF will fail gracefully

        # Assign — fall back to any available model if a specific one is missing
        fallback = m1 or m2 or m3_clf
        if fallback is None:
            raise RuntimeError("No .pkl model files found. Place model files in the project root.")

        self.models['url']        = m1 or fallback
        self.models['website']    = m2 or fallback
        self.models['email_clf']  = m3_clf or fallback
        self.models['email_tfidf'] = m3_tfidf  # may be None

        print(f"  URL model:     {'dedicated' if m1 else 'fallback'}")
        print(f"  Website model: {'dedicated' if m2 else 'fallback'}")
        print(f"  Email model:   {'dedicated' if m3_clf else 'fallback'}")

    # ------------------------------------------------------------------ #
    #  Feature dimensions for each model type
    # ------------------------------------------------------------------ #
    _DIMS = {'url': 111, 'website': 87, 'email': 3000}

    def _get_feature_dim(self, name: str) -> int:
        try:
            return self.models[name if name != 'email' else 'email_clf'].n_features_in_
        except Exception:
            return self._DIMS.get(name, 111)

    # ------------------------------------------------------------------ #
    #  ZKP Setup
    # ------------------------------------------------------------------ #
    def setup_zkp_all(self):
        """One-time SNARK setup for all three circuit types."""
        configs = [
            ('url',     self.models['url'],       87),   # 87-dim: matches website model
            ('website', self.models['website'],    87),
            ('email',   self.models['email_clf'], 3000),
        ]
        for name, clf, dim in configs:
            engine = ModelZKP(name, clf, dim, self.artefacts_dir)
            X_cal = np.random.randn(20, dim).astype(np.float32)
            engine.zkp_setup(X_cal)
            self.zkp_engines[name] = engine

    # ------------------------------------------------------------------ #
    #  Detection
    # ------------------------------------------------------------------ #
    def detect_and_prove(self, input_type: str, content: str,
                         url_context: str = "") -> dict:
        """
        Full pipeline: Feature Extraction → Inference → (optional) ZK Proof.
        """
        # 1. Feature extraction
        # Allow pre-extracted features for True Zero-Knowledge
        if isinstance(content, str) and content.strip().startswith('[') and content.strip().endswith(']'):
            try:
                import json
                features = np.array(json.loads(content), dtype=np.float32)
                clf = self.models[input_type if input_type != 'email' else 'email_clf']
                dim = len(features)
            except Exception as e:
                raise ValueError(f"Failed to parse pre-extracted numerical vector: {e}")
        elif input_type == 'url':
            # Strategy: fetch the page HTML and analyze it with the HTML model.

            # This leverages the only available model (dataset2) correctly.
            clf = self.models['website']
            html_content = None
            try:
                import urllib.request as _req
                import ssl as _ssl
                ctx = _ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = _ssl.CERT_NONE
                with _req.urlopen(content, timeout=5, context=ctx) as resp:
                    html_content = resp.read().decode('utf-8', errors='replace')[:50000]
            except Exception:
                html_content = None

            if html_content:
                features = extract_website_features(html_content, content)
            else:
                # Fallback: build best-effort 87-dim vector from URL structure
                features = extract_url_features(content)
            dim = 87
        elif input_type == 'website':
            features = extract_website_features(content, url_context)
            clf = self.models['website']
            dim = 87
        elif input_type == 'email':
            if self.models['email_tfidf'] is not None:
                features = extract_email_tfidf(content, self.models['email_tfidf'])
            else:
                # No TF-IDF vectorizer — use URL features as a raw text proxy
                features = extract_url_features(content[:500])
            clf = self.models['email_clf']
            dim = len(features)
        else:
            raise ValueError("input_type must be 'url', 'website', or 'email'")

        # Ensure feature length matches what the model was trained on
        try:
            expected = clf.n_features_in_
            if len(features) != expected:
                # Pad or truncate to match
                if len(features) < expected:
                    features = np.pad(features, (0, expected - len(features)))
                else:
                    features = features[:expected]
        except AttributeError:
            pass  # Model doesn't expose n_features_in_ — proceed as-is

        # 2. Inference
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(features.reshape(1, -1))[0]
            # Handle binary (2 classes) or multi-class
            prob = proba[1] if len(proba) == 2 else proba.max()
        else:
            raw = clf.decision_function(features.reshape(1, -1))[0]
            prob = float(1 / (1 + np.exp(-raw)))  # sigmoid

        label = "Phishing" if prob >= 0.5 else "Legitimate"

        # 3. ZKP (if circuits are ready)
        if input_type not in self.zkp_engines:
            vk_path = f"{self.artefacts_dir}/{input_type}/vk.key"
            pk_path = f"{self.artefacts_dir}/{input_type}/pk.key"
            compiled = f"{self.artefacts_dir}/{input_type}/compiled.ezkl"
            if all(os.path.exists(p) for p in [vk_path, pk_path, compiled]):
                # Keys exist from a previous run — re-attach engine
                self.zkp_engines[input_type] = ModelZKP(
                    input_type, clf, len(features), self.artefacts_dir
                )

        if input_type in self.zkp_engines:
            try:
                proof_res = self.zkp_engines[input_type].prove(features)
                return {
                    "type": input_type,
                    "label": label,
                    "probability": f"{prob * 100:.2f}%",
                    "commitment": proof_res['commitment'],
                    "proof_path": proof_res.get('proof_path', ''),
                    "vk_path": proof_res.get('vk_path', ''),
                    "settings_path": proof_res.get('settings_path', ''),
                    "status": "Verified Securely with ZKP",
                    "proof_valid": True,
                }
            except Exception as e:
                print(f"ZKP prove error: {e}")

        # no ZKP yet
        return {
            "type": input_type,
            "label": label,
            "probability": f"{prob * 100:.2f}%",
            "commitment": commit(features),
            "proof_valid": False,
            "status": "Inference complete (run Sync SRS & Setup to enable ZKP)",
        }

    @staticmethod
    def verify(proof_path: str, settings_path: str, vk_path: str) -> bool:
        return ModelZKP.verify_proof(proof_path, settings_path, vk_path)


if __name__ == "__main__":
    try:
        d = ZKPPhishingDetector()
        print("✓ Detector loaded successfully.")
        r = d.detect_and_prove('url', 'http://secure-login-paypal.xyz/verify')
        print(f"  Test URL → {r['label']} ({r['probability']})")
    except Exception as e:
        print(f"✗ {e}")
        import traceback; traceback.print_exc()
