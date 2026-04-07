"""
app.py
======
Flask-based Web Application for the ZKP Phishing Detection System.
Provides a user-friendly interface to:
1. Input URLs, HTML, or Email text for analysis.
2. View real-time phishing detection results.
3. Generate and verify Zero-Knowledge Proofs for the predictions.
"""



import asyncio
import os
import json
import logging
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from detector import ZKPPhishingDetector

# Initialize the Flask application
app = Flask(__name__)

# Rate Limiter Setup
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Core Detector instance - manages models and ZKP logic
# This will load the .pkl files on startup
detector = ZKPPhishingDetector(model_dir="models")

# Validation Constraints
MAX_LENGTHS = {'url': 2048, 'website': 512000, 'email': 51200}
def validate_input(input_type, content):
    if not content or not isinstance(content, str):
        raise ValueError("Input must be a non-empty string")
    max_len = MAX_LENGTHS.get(input_type, 10000)
    if len(content) > max_len:
        raise ValueError(f"{input_type} input exceeds max length of {max_len} chars")
    
    # Block null bytes and control chars (except newlines/tabs for email/html)
    if '\x00' in content:
        raise ValueError("Null bytes not permitted in input")
        
    if input_type == 'url':
        from urllib.parse import urlparse
        parsed = urlparse(content)
        if parsed.scheme not in ('http', 'https'):
            raise ValueError("URL must use http or https scheme")
            
    return content.strip()

def check_zkp_status() -> dict:
    """
    Checks if the ZK circuits have been previously set up (compiled).
    If a verification key (vk.key) exists, the circuit is considered ready.

    Returns:
        dict: Status (Boolean) for each model type.
    """
    status = {}
    for name in ['url', 'website', 'email']:
        path = f"zkp_artefacts/{name}/vk.key"
        status[name] = os.path.exists(path)
    return status

@app.route('/')
def index():
    """
    Renders the main dashboard UI.
    Passes the current ZKP setup status to the frontend.
    """
    return render_template('index.html', zkp_status=check_zkp_status())

@app.route('/api/detect', methods=['POST'])
@limiter.limit("20 per minute")
def detect():
    """
    API endpoint for performing a detection.
    Expects JSON input with 'type' and 'content'.
    """
    data = request.json
    input_type = data.get('type')  # 'url', 'website', or 'email'
    raw_content = data.get('content')
    url_context = data.get('url_context', '')
    
    try:
        content = validate_input(input_type, raw_content)
        # Perform extraction, inference, and (if setup) ZK proving
        result = detector.detect_and_prove(input_type, content, url_context)
        return jsonify(result)
    except Exception as e:
        # Generic error handling for robust API behavior
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e), "status": "Failed"}), 400

@app.route('/api/extract_local', methods=['POST'])
def extract_local():
    """
    Simulates a Client-Side (Browser) feature extraction process.
    In a fully distributed ZKP system, this extraction happens directly on
    the user's device so raw data never traverses the network.
    Returns the anonymous numerical vector representing the email content.
    """
    data = request.json
    content = data.get('content')
    try:
        from features import extract_url_features
        # Use our updated 87-dim URL heuristic parser for email texts
        features = extract_url_features(content[:1000])
        # Return as a JSON list
        return jsonify({"features": features.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/setup_zkp', methods=['POST'])
@limiter.limit("2 per hour")
def setup_zkp():
    """
    API endpoint to trigger the one-time ZK SNARK setup.
    Warning: This is computationally intensive.
    """
    try:
        detector.setup_zkp_all()
        return jsonify({"message": "ZKP Setup Complete for all models"})
    except Exception as e:
        return jsonify({"error": str(e), "status": "Setup Failed"}), 500

@app.route('/api/verify', methods=['POST'])
def verify_proof():
    """
    API endpoint to verify an existing ZK proof.
    This allows third-party auditors to confirm validity without the model.
    """
    data = request.json
    try:
        # Validate the proof against the verification key
        valid = detector.verify(
            data['proof_path'], 
            data['settings_path'], 
            data['vk_path']
        )
        return jsonify({"valid": bool(valid)})
    except Exception as e:
        return jsonify({"error": str(e), "status": "Verification Error"}), 400

if __name__ == "__main__":
    # Start the development server
    # Note: Use a production server like Gunicorn for deployment
    app.run(debug=True, port=5000)
