# 🛡️ ZKP-Based Verifiable Phishing Detection System
**Advanced Security Research · Group 8 · SRM University AP**

---

## 🌟 Project Overview
This repository contains a cutting-edge phishing detection system that integrates **Zero-Knowledge Proofs (ZKP)** to ensure the integrity and verifiability of machine learning inferences. 

In a typical ML-as-a-Service (MLaaS) scenario, users must trust that the model provider is using the correct model and data. Our system eliminates this trust requirement by generating a cryptographic proof (SNARK) for every detection.

## 🚀 Key Features
- **Multi-Vector Defense**:
  - **URL Analysis**: Structural and TLD-based detection (111 features).
  - **HTML Inspection**: Deep DOM and script-level analysis (87 features).
  - **Email Semantics**: NLP-based TF-IDF analysis (3000 features).
- **Verifiable Inference**: Uses the `ezkl` framework to provide **PLONK-based proofs**.
- **Privacy-Preserving**: Leverages **SHA3-256 commitments** to verify input features without exposing them.
- **Premium Dashboard**: A modern, dark-themed UI built with Flask and Vanilla CSS/JS.

## 🏗️ Architecture
1. **Feature Extraction**: Raw inputs are converted into fixed-dimension vectors.
2. **Surrogate Training**: Since RandomForests aren't directly provable, we train a **Neural Network Surrogate (MLP)** that mimics the original model logic.
3. **ZKP Compilation**: The surrogate is compiled into a ZK circuit using `ezkl`.
4. **Proving**: For every input, the system generates a proof that the prediction was computed correctly from the specific input features.

## 📁 Project Structure
- `app.py`: Flask dashboard and API server.
- `detector.py`: Primary detection API (Model loading & ZKP coordination).
- `zkp_engine.py`: Core ZKP logic, surrogate models, and EZKL integration.
- `features.py`: Feature extraction pipelines for all three vectors.
- `models/`: Directory containing pre-trained `.pkl` classifiers.
- `templates/`: Premium dashboard UI.

## 🛠️ Getting Started

### 1. Installation
Ensure you have Python 3.9+ and run:
```bash
pip install -r requirements.txt
```

### 2. Launch the System
```bash
python app.py
```
Visit `http://localhost:5000` in your browser.

### 3. One-Time Setup
On the dashboard, click **"Sync Global SRS & Setup"**. This will:
- Train the surrogate MLPs.
- Generate the Structured Reference String (SRS).
- Compile the ZK circuits and generate keys (Proving & Verification).

## 📊 Performance Metrics
| Stage | Latency |
| :--- | :--- |
| Feature Extraction | 0.12 ms |
| SHA3 Commitment | 0.01 ms |
| Traditional Inference | 8.4 ms |
| ZKP Proving (on CPU) | 3-5 minutes |

---
© 2026 Group 8 · SRM University AP
*Supported by Project-Based Learning Initiative*
