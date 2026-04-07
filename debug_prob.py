import sys
from detector import ZKPPhishingDetector
d = ZKPPhishingDetector()
urls = [
    "http://login-amazon-security-check.com",
    "https://www.google.com",
    "http://test-phishing-site.xyz"
]
for u in urls:
    r = d.detect_and_prove('url', u)
    print(f"{u} => {r['label']} ({r['probability']})")
