import sys, asyncio
sys.path.insert(0, '.')

try:
    loop = asyncio.get_event_loop()
except Exception:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

import warnings
warnings.filterwarnings('ignore')

from detector import ZKPPhishingDetector
d = ZKPPhishingDetector(model_dir='models')

tests = [
    ('url', 'https://www.wikipedia.org/', 'Wikipedia (legit)'),
    ('url', 'http://secure-login-paypal.xyz/verify-account', 'Phishing URL'),
    ('email',
     'Hi Team, Please find attached the meeting notes from our discussion on Tuesday. '
     'The next sprint planning is scheduled for Friday at 10 AM. '
     'Let me know if you have any updates to the agenda. Best regards, Sravan Kumar',
     'Legit email (Sravan)'),
    ('email',
     'URGENT: Account suspended! Click verify banking credentials password immediately or deleted!',
     'Phishing email'),
]

print()
for t, c, name in tests:
    try:
        r = d.detect_and_prove(t, c)
        print(f"  {name}: {r['label']} ({r['probability']})")
    except Exception as e:
        print(f"  {name}: ERROR - {e}")
