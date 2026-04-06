from detector import ZKPPhishingDetector
d = ZKPPhishingDetector()

tests = [
    ("url", "http://test-phishing-site.xyz"),
    ("url", "https://www.google.com"),
    ("url", "http://secure-login-paypal-verify-account.xyz/confirm"),
    ("website", "<html><form action='http://evil.xyz'><input type='password'></form><script>window.open('a')</script></html>"),
    ("website", "<html><h1>Welcome to Wikipedia</h1><p>Safe content</p></html>"),
]
for t, c in tests:
    r = d.detect_and_prove(t, c)
    print(f"{t}: {r['label']} ({r['probability']}) -- {c[:70]}")
