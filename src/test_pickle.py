
import pickle

with open("models/transaction_risk_bundle.pkl", "rb") as file:
    bundle = pickle.load(file)

model = bundle["model"]

print("Pickle loaded successfully!")
print("Model type:", type(model).__name__)
print("Number of features:", len(bundle["features"]))
print("Hybrid threshold:", bundle["hybrid_threshold"])

print("All bundle keys:", list(bundle.keys()))
