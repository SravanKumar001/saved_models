import sys
from detector import ZKPPhishingDetector

d = ZKPPhishingDetector()
tests = [
    ('email', 'Hello John, how are you today?'),
    ('email', 'URGENT: Verify your paypal account password immediately or we will suspend it. Click here to login securely.')
]
for t, c in tests:
    r = d.detect_and_prove(t, c)
    print(f"{t}: {r['label']} ({r['probability']})")
