import joblib, numpy as np

model = joblib.load("best_model_dataset2.pkl")
print("Model type:", type(model).__name__)
try:
    print("n_features_in_:", model.n_features_in_)
    print("classes_:", model.classes_)
except Exception as e:
    print("attr error:", e)

# Try all dims to find which one doesn't error
for dim in [10, 20, 30, 50, 87, 100, 111, 200, 500, 3000]:
    try:
        dummy = np.zeros((1, dim))
        pred = model.predict(dummy)
        proba = model.predict_proba(dummy)
        print(f"dim={dim}: pred={pred[0]}, phish_prob={proba[0][1]:.3f}  <-- WORKS")
    except Exception as e:
        print(f"dim={dim}: FAIL ({str(e)[:50]})")
