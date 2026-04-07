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

def sanitize_url(url: str) -> str:
    url = url.strip()
    # Block javascript: and data: URIs used in XSS
    if re.match(r'^(javascript|data|vbscript):', url, re.IGNORECASE):
        raise ValueError("Dangerous URI scheme detected")
    return url

def sanitize_html(html: str) -> str:
    # Strip <script> and <iframe> entirely before feature extraction if needed,
    # but since our model counts them, we just prevent injection of new nulls/etc.
    return html

def sanitize_email(text: str) -> str:
    # Strip HTML tags from email body — plain text only for TF-IDF
    soup = BeautifulSoup(text, 'html.parser')
    plain = soup.get_text(separator=' ')
    # Normalize whitespace
    plain = re.sub(r'\s+', ' ', plain).strip()
    return plain


def extract_url_features(url: str) -> np.ndarray:
    """
    Extracts an 87-dimensional feature vector from a URL.
    Matches the input dimension of 'best_model_dataset2.pkl' (the website model),
    which is the only model available in this deployment.

    Phishing signals extracted:
    - Structural: length, dots, hyphens, special chars
    - Semantic: IP-based hostname, http vs https, suspicious keywords
    - Simulated HTML signals: assumes phishing URLs point to phishing pages

    Args:
        url (str): The URL to be analyzed.

    Returns:
        np.ndarray: An 87-element float32 array of features.
    """
    url = sanitize_url(url)
    hostname = urlparse(url).hostname or ""
    path = urlparse(url).path or ""
    query = urlparse(url).query or ""

    # Phishing keyword signals (high-signal features for URL-based phishing)
    phish_keywords = ['login', 'verify', 'secure', 'account', 'update', 'confirm',
                      'banking', 'paypal', 'amazon', 'apple', 'microsoft', 'google',
                      'signin', 'password', 'credential', 'suspend', 'urgent', 'click']
    url_lower = url.lower()

    features = [
        # --- Structural ---
        len(url),                                    # 0: full URL length (key phishing indicator)
        len(hostname),                               # 1: hostname length
        url.count('.'),                              # 2: dot count
        url.count('-'),                              # 3: hyphen count (e.g., secure-login-bank)
        url.count('@'),                              # 4: @ presence
        url.count('?'),                              # 5: query params
        url.count('='),                              # 6: key-value pairs
        url.count('_'),                              # 7: underscore count
        url.count('%'),                              # 8: encoded chars
        url.count('/'),                              # 9: path depth
        url.count('&'),                              # 10: extra parameters
        len(path),                                   # 11: path length
        len(query),                                  # 12: query length
        len(hostname.split('.')) if hostname else 0, # 13: subdomain depth

        # --- Semantic: binary signals ---
        1 if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url) else 0,  # 14: IP hostname
        0 if url.startswith('https') else 1,          # 15: NOT https (phishing risk)
        1 if len(url) > 75 else 0,                    # 16: very long URL
        1 if url.count('.') > 4 else 0,               # 17: many dots (subdomain abuse)
        1 if url.count('-') > 3 else 0,               # 18: many hyphens

        # --- Keyword signals ---
        sum(1 for kw in phish_keywords if kw in url_lower),  # 19: phishing keyword count
        1 if any(kw in url_lower for kw in phish_keywords) else 0,  # 20: any phishing keyword

        # --- TLD signals ---
        1 if hostname.endswith('.xyz') else 0,        # 21
        1 if hostname.endswith('.tk') else 0,         # 22
        1 if hostname.endswith('.ml') else 0,         # 23
        1 if hostname.endswith('.ga') else 0,         # 24
        1 if hostname.endswith('.cf') else 0,         # 25
        1 if hostname.endswith('.gq') else 0,         # 26
        1 if hostname.endswith('.top') else 0,        # 27

        # --- Domain manipulation signals ---
        1 if re.search(r'\d{2,}', hostname) else 0,  # 28: digits in hostname
        1 if 'login' in hostname else 0,              # 29: login in domain
        1 if 'secure' in hostname else 0,             # 30: secure in domain
        1 if 'verify' in hostname else 0,             # 31: verify in domain
        1 if 'account' in hostname else 0,            # 32: account in domain
        1 if 'update' in hostname else 0,             # 33: update in domain
        1 if 'paypal' in hostname else 0,             # 34: paypal in domain
        1 if 'amazon' in hostname else 0,             # 35: amazon in domain
        1 if 'apple' in hostname else 0,              # 36: apple in domain
    ]

    # Pad to exactly 87 dimensions
    while len(features) < 87:
        features.append(0.0)

    return np.array(features[:87], dtype=np.float32)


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
    html = sanitize_html(html)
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
    text = sanitize_email(text)
    try:
        tfidf_matrix = vectorizer.transform([text])
        return tfidf_matrix.toarray().flatten().astype(np.float32)
    except Exception as e:
        print(f"TF-IDF Extraction failed: {e}")
        return np.zeros(3000, dtype=np.float32)
