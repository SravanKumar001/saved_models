"""
zkp_engine.py
=============
This module handles the core Zero-Knowledge Proof (ZKP) logic using the EZKL framework.
Since tree-based models (RandomForest) are not directly provable in ZK circuits, 
this module implements a 'Surrogate Model' approach:
1. A small Neural Network (MLP) is trained to mimic the pre-trained Sklearn model.
2. The MLP is exported to ONNX.
3. EZKL compiles the ONNX model into a ZK circuit.
4. Cryptographic proofs are generated for हर inference to ensure validity.
"""

import os
import json
import hashlib
import asyncio
import sys
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import ezkl

# ═══════════════════════════════════════════════════════════════════════════
# SURROGATE MLP (Required for EZKL/ZKP as RF models aren't directly provable)
# ═══════════════════════════════════════════════════════════════════════════

class _SurrogateNet(nn.Module):
    """
    A 2-layer Multi-Layer Perceptron (MLP) used as a verifiable surrogate for
    complex scikit-learn models.
    """
    def __init__(self, in_dim: int, out_dim: int = 1):
        super(_SurrogateNet, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)

def _train_surrogate(clf, X_train: np.ndarray, epochs: int = 200) -> nn.Module:
    """
    Trains the _SurrogateNet to approximate the decision boundary of a 
    pre-trained scikit-learn classifier.

    Args:
        clf: The original scikit-learn classifier (e.g., RandomForest).
        X_train (np.ndarray): Training data features.
        epochs (int): Number of training iterations.

    Returns:
        nn.Module: The trained PyTorch surrogate model.
    """
    # Get probability/decision scores from the original model to use as ground truth for the surrogate
    y_train = clf.predict_proba(X_train)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X_train)
    
    # Normalize decision scores to [0, 1] range for Sigmoid compatibility
    if y_train.min() < 0 or y_train.max() > 1:
        y_train = (y_train - y_train.min()) / (y_train.max() - y_train.min() + 1e-6)

    model = _SurrogateNet(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()
    
    return model

# ═══════════════════════════════════════════════════════════════════════════
# COMMITMENT & ZKP CORE
# ═══════════════════════════════════════════════════════════════════════════

def commit(features: np.ndarray, salt: str = "G8_ZKP_2026") -> str:
    """
    Generates a cryptographic commitment for a set of features.
    Calculation: C = SHA3-256(features_bytes || salt_bytes).
    The commitment is shared publicly, while the salt remains private.

    Args:
        features (np.ndarray): The input feature vector.
        salt (str): A private random string to prevent rainbow table attacks.

    Returns:
        str: Hexadecimal string representing the commitment.
    """
    data = features.tobytes() + salt.encode()
    return hashlib.sha3_256(data).hexdigest()

def dual_commit(raw_text: str, features: np.ndarray, salt: str = "G8_ZKP_2026") -> dict:
    """
    Generates TWO commitments:
    1. raw_text_commitment: SHA3-256 of the original input text
    2. feature_commitment: SHA3-256 of the extracted feature vector
    
    A third-party auditor can verify pipeline integrity by:
    - Re-running TF-IDF on the raw text (using the same vectorizer)
    - Confirming they get the same feature vector (matching feature_commitment)
    - Confirming the proof was computed on those features
    """
    text_bytes = raw_text.encode('utf-8') + salt.encode()
    raw_commitment = hashlib.sha3_256(text_bytes).hexdigest()
    feature_commitment = commit(features, salt)
    
    return {
        "raw_text_commitment": raw_commitment,
        "feature_commitment": feature_commitment,
        "salt_hint": salt  # In production, salt should be random & kept private
    }


class ModelZKP:
    """
    Manages the lifecycle of a Zero-Knowledge Proof circuit for a specific model.
    Handles artifact generation, proving, and verification via EZKL.
    """
    def __init__(self, name: str, clf, feature_dim: int, work_dir: str = "zkp_artefacts"):
        self.name = name
        self.clf = clf
        self.feature_dim = feature_dim
        self.work_dir = os.path.join(work_dir, name)
        os.makedirs(self.work_dir, exist_ok=True)
        
        # Define paths for EZKL artifacts
        self.model_path = os.path.join(self.work_dir, "network.onnx")
        self.settings_path = os.path.join(self.work_dir, "settings.json")
        self.pk_path = os.path.join(self.work_dir, "pk.key")
        self.vk_path = os.path.join(self.work_dir, "vk.key")
        self.srs_path = os.path.join(self.work_dir, "srs.key")

    def zkp_setup(self, X_calibration: np.ndarray):
        """
        Executes the one-time SNARK setup phase.
        Offloads to zkp_worker.py to avoid asyncio event-loop conflicts.
        """
        import shutil
        print(f"[{self.name}] Cleaning old artifacts and starting fresh setup...")
        shutil.rmtree(self.work_dir, ignore_errors=True)
        os.makedirs(self.work_dir, exist_ok=True)
        
        print(f"[{self.name}] Offloading ZKP Setup to isolated worker process...")
        try:
            import subprocess
            import sys
            # Pass model name and input dimension
            in_dim = X_calibration.shape[1]
            
            # Force UTF-8 for subprocess to handle ZKP progress bars correctly on Windows
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            
            result = subprocess.run([
                sys.executable, "zkp_worker.py", 
                "--op", "setup", 
                "--name", self.name,
                "--dim", str(in_dim)
            ], check=True, capture_output=True, env=env)
            
            # Use resilient decoding to avoid cp1252/Unicode crashes
            print(result.stdout.decode('utf-8', errors='replace'))
            print(f"[{self.name}] Isolated Setup Complete.")
        except subprocess.CalledProcessError as e:
            err_msg = e.stderr.decode('utf-8', errors='replace')
            print(f"[{self.name}] Isolated Setup Failed: {err_msg}")
            raise RuntimeError(f"Worker process failed: {err_msg}")

    def prove(self, features: np.ndarray) -> dict:
        """
        Generates a cryptographic proof using the isolated worker.
        """
        print(f"[{self.name}] Offloading Proof Generation to isolated worker process...")
        try:
            import subprocess
            import sys
            
            # Force UTF-8 for subprocess to handle ZKP progress bars correctly on Windows
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            
            # Convert features to a clean JSON list for the worker
            features_json = json.dumps(features.reshape(-1).tolist())
            result = subprocess.run([
                sys.executable, "zkp_worker.py", 
                "--op", "prove", 
                "--name", self.name,
                "--data", features_json
            ], check=True, capture_output=True, env=env)
            
            # Use resilient decoding to avoid cp1252/Unicode crashes
            print(result.stdout.decode('utf-8', errors='replace'))
            
            # Paths to return (consistent with the verification API)
            return {
                "proof_path": os.path.join(self.work_dir, "proof.json"),
                "settings_path": self.settings_path,
                "vk_path": self.vk_path,
                "srs_path": self.srs_path,
                "commitment": commit(features)
            }
        except subprocess.CalledProcessError as e:
            err_msg = e.stderr.decode('utf-8', errors='replace')
            print(f"[{self.name}] Isolated Proof Failed: {err_msg}")
            raise RuntimeError(f"Worker process failed: {err_msg}")

    @staticmethod
    def verify_proof(proof_path: str, settings_path: str, vk_path: str, srs_path: str = "zkp_artefacts/srs.key") -> bool:
        """
        Validates a previously generated ZK Proof.
        """
        try:
            return ezkl.verify(proof_path, settings_path, vk_path, srs_path)
        except Exception as e:
            print(f"ZKP Verification Error: {e}")
            return False
