"""
features.py
===========
This module provides standardized feature extraction logic for the ZKP Phishing Detection system.
It supports extraction from URLs, raw HTML (Websites), and Email content (using TF-IDF).
All extractors return fixed-length float32 numpy arrays, ensuring compatibility with the
downstream ZKP engine and ML models.
"""

import re
import numpy as np
from urllib.parse import urlparse
from bs4 import BeautifulSoup
import joblib

def extract_url_features(url: str) -> np.ndarray:
    """
    Extracts a 111-dimensional feature vector from a given URL.
    
    The features include structural indicators (length, counts of specific characters),
    semantic signals (presence of IP addresses, 'HTTPS' usage), and padding to 
    match the requirement of 'best_model_dataset1.pkl'.

    Args:
        url (str): The URL to be analyzed.

    Returns:
        np.ndarray: A 111-element float32 array of features.
    """
    hostname = urlparse(url).hostname or ""
    path = urlparse(url).path or ""
    
    features = [
        len(url),                   # Full URL length
        len(hostname),              # Hostname (FQDN) length
        url.count('.'),             # Number of dots
        url.count('-'),             # Number of hyphens
        url.count('@'),             # Presence of '@' (common in phishing)
        url.count('?'),             # Number of query parameters
        url.count('='),             # Number of key-value pairs
        url.count('_'),             # Underscore count
        url.count('~'),             # Tilde count
        url.count('%'),             # Encoded character count
        url.count('&'),             # Additional parameter separators
        url.count('!'),             # Exclamation marks
        url.count('*'),             # Asterisks
        url.count(','),             # Commas
        url.count('//')             # Double slash (beyond protocol)
    ]
    
    # Binary indicators
    features.append(1 if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url) else 0) # IP-based hostname
    features.append(1 if "https" in url.lower() else 0)                                # Use of HTTPS
    
    # Padding step to ensure the vector length matches the fixed model input (111)
    while len(features) < 111:
        features.append(0.0)
    
    return np.array(features, dtype=np.float32)

def extract_website_features(html: str, url: str = "") -> np.ndarray:
    """
    Extracts an 87-dimensional feature vector from raw HTML content.
    
    Key indicators include the presence of sensitive fields (password, login), 
    external script dependencies, and suspicious DOM structures.

    Args:
        html (str): The raw HTML content of the page.
        url (str, optional): The URL of the page for contextual analysis. Defaults to "".

    Returns:
        np.ndarray: An 87-element float32 array of features.
    """
    soup = BeautifulSoup(html, 'html.parser')
    features = [
        len(html),                                          # Raw payload size
        len(soup.find_all('form')),                         # Total form count
        len(soup.find_all('input', {'type': 'password'})), # Login-sensitive fields
        len(soup.find_all('iframe')),                       # Use of iframes (often for overlays)
        len(soup.find_all('a')),                            # Total outgoing links
        len(soup.find_all('script')),                       # Script dependencies
        len(soup.find_all('img'))                           # Media density
    ]
    
    # JavaScript/DOM suspicious behavior patterns
    features.append(1 if "window.open" in html else 0)         # Pop-up attempts
    features.append(1 if "document.oncontextmenu" in html else 0) # Right-click blocking
    
    # Padding to ensure 87 dimensions for 'best_model_dataset2.pkl'
    while len(features) < 87:
        features.append(0.0)
        
    return np.array(features, dtype=np.float32)

def extract_email_tfidf(text: str, vectorizer) -> np.ndarray:
    """
    Transforms email text into a 3000-dimensional TF-IDF feature vector.

    Args:
        text (str): The raw text of the email.
        vectorizer: The pre-trained TfidfVectorizer object.

    Returns:
        np.ndarray: A 3000-element float32 array representing word importance.
    """
    try:
        tfidf_matrix = vectorizer.transform([text])
        return tfidf_matrix.toarray().flatten().astype(np.float32)
    except Exception as e:
        print(f"TF-IDF Extraction failed: {e}")
        return np.zeros(3000, dtype=np.float32)
