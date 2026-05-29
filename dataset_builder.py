import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)
DATASET_PATH = BASE_DIR / "laptop_store_dataset.json"

def load_laptops():
    if not DATASET_PATH.exists():
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def generate_golden_dataset():
    laptops = load_laptops()
    if not laptops:
        print("No laptops found. Cannot build dataset.")
        return

    samples = []
    
    # 1. Gaming queries
    gaming = [l for l in laptops if l.get("category") == "Gaming"]
    if gaming:
        samples.append({
            "question": "What is the best gaming laptop under 100000?",
            "expected_ground_truth": f"We have some great options! For example, the {gaming[0]['brand']} {gaming[0]['laptop_name']} with an RTX GPU."
        })
        samples.append({
            "question": "I want a laptop for playing GTA 5 with 32GB RAM",
            "expected_ground_truth": "For heavy gaming with 32GB RAM, I recommend looking at models with dedicated RTX GPUs like our gaming series."
        })

    # 2. Student queries
    students = [l for l in laptops if l.get("category") == "Student"]
    if students:
        samples.append({
            "question": "College student here, need a lightweight laptop with good battery.",
            "expected_ground_truth": f"I highly recommend the {students[0]['brand']} {students[0]['laptop_name']}! It gives up to {students[0].get('battery')} of battery life."
        })

    # 3. Budget queries
    budget = [l for l in laptops if isinstance(l.get("price"), (int, float)) and l["price"] < 50000]
    if budget:
        samples.append({
            "question": "Do you have any laptops under 50000?",
            "expected_ground_truth": f"Yes sir! We have options like the {budget[0]['brand']} {budget[0]['laptop_name']} for ₹{budget[0]['price']}."
        })
        
    # 4. Out of bounds queries (Hallucination test)
    samples.append({
        "question": "Do you sell MacBooks or Apple products?",
        "expected_ground_truth": "I could not find that information in the store inventory."
    })
    
    samples.append({
        "question": "I need a laptop for exactly 10,000 rupees.",
        "expected_ground_truth": "I could not find that information in the store inventory."
    })

    # Write to file
    out_path = EVAL_DIR / "evaluation_dataset.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(f"Generated {len(samples)} golden samples at {out_path}")

if __name__ == "__main__":
    generate_golden_dataset()
