import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "observability" / "eval_logs.db"

def get_all_logs_df() -> pd.DataFrame:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM interaction_logs", conn)
        conn.close()
        # Convert timestamp to datetime
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except sqlite3.OperationalError:
        return pd.DataFrame()

def get_kpis() -> dict:
    df = get_all_logs_df()
    if df.empty:
        return {
            "avg_faithfulness": 0.0,
            "avg_relevancy": 0.0,
            "hallucination_rate": 0.0,
            "failed_queries": 0,
            "avg_latency": 0.0,
            "total_queries": 0
        }
    
    kpis = {
        "avg_faithfulness": df['faithfulness'].mean(skipna=True) if 'faithfulness' in df else 0.0,
        "avg_relevancy": df['answer_relevancy'].mean(skipna=True) if 'answer_relevancy' in df else 0.0,
        "failed_queries": int(df['failed_query'].sum()),
        "avg_latency": df['latency_ms'].mean(skipna=True),
        "total_queries": len(df)
    }
    
    # Hallucination Rate: % of queries where faithfulness < 0.8
    if 'faithfulness' in df and not df['faithfulness'].isna().all():
        eval_subset = df.dropna(subset=['faithfulness'])
        hallucinated = len(eval_subset[eval_subset['faithfulness'] < 0.8])
        kpis['hallucination_rate'] = (hallucinated / len(eval_subset)) * 100 if len(eval_subset) > 0 else 0.0
    else:
        kpis['hallucination_rate'] = 0.0
        
    return kpis
