import json
import pandas as pd
from datasets import Dataset
from pathlib import Path
import sys
import os

# Ensure project root is in path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from rag_agent import LaptopStoreAgent
from evaluation.metrics import get_ragas_metrics
from observability.logger import eval_logger
from ragas import evaluate

EVAL_DATASET = BASE_DIR / "evaluation" / "evaluation_dataset.json"

def run_evaluation():
    if not EVAL_DATASET.exists():
        eval_logger.error("Evaluation dataset not found. Run dataset_builder.py first.")
        return

    with open(EVAL_DATASET, "r", encoding="utf-8") as f:
        samples = json.load(f)

    agent = LaptopStoreAgent()
    eval_logger.info(f"Starting evaluation run on {len(samples)} samples...")

    data_for_ragas = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    for sample in samples:
        q = sample["question"]
        gt = sample["expected_ground_truth"]
        
        # Run agent in eval_mode to get contexts
        ans, contexts_dicts = agent.ask(q, eval_mode=True)
        
        # Ragas expects context as list of strings
        context_strings = [
            f"{c.get('brand')} {c.get('laptop_name')} - {c.get('processor')} - {c.get('price')}"
            for c in contexts_dicts
        ]
        
        data_for_ragas["question"].append(q)
        data_for_ragas["answer"].append(ans)
        data_for_ragas["contexts"].append(context_strings)
        data_for_ragas["ground_truth"].append(gt)

    dataset = Dataset.from_dict(data_for_ragas)
    
    metrics, llm, embeddings = get_ragas_metrics()
    
    eval_logger.info("Running Ragas metrics...")
    try:
        # Evaluate
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False
        )
        
        df = result.to_pandas()
        
        out_csv = BASE_DIR / "evaluation" / "eval_results.csv"
        out_json = BASE_DIR / "evaluation" / "eval_results.json"
        
        df.to_csv(out_csv, index=False)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2, default=str)
            
        eval_logger.info(f"Evaluation complete. Results saved to {out_csv}")
        print("Evaluation Scores:")
        print(result)
        
    except Exception as e:
        eval_logger.error(f"Evaluation failed: {e}")

if __name__ == "__main__":
    run_evaluation()
