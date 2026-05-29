import sqlite3
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "observability" / "eval_logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interaction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            user_question TEXT,
            retrieved_contexts TEXT,
            context_length INTEGER,
            response TEXT,
            response_length INTEGER,
            latency_ms REAL,
            retrieval_score REAL,
            faithfulness REAL,
            answer_relevancy REAL,
            context_precision REAL,
            context_recall REAL,
            failed_query BOOLEAN
        )
    ''')
    conn.commit()
    conn.close()

def log_interaction(
    user_question: str,
    retrieved_contexts: list,
    response: str,
    latency_ms: float,
    retrieval_score: float = 0.0,
    failed_query: bool = False
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    context_str = json.dumps(retrieved_contexts)
    
    cursor.execute('''
        INSERT INTO interaction_logs (
            timestamp, user_question, retrieved_contexts, context_length,
            response, response_length, latency_ms, retrieval_score, failed_query
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        datetime.now().isoformat(),
        user_question,
        context_str,
        len(context_str),
        response,
        len(response),
        latency_ms,
        retrieval_score,
        failed_query
    ))
    
    conn.commit()
    conn.close()

def update_eval_metrics(log_id: int, faithfulness: float, answer_relevancy: float, context_precision: float, context_recall: float):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE interaction_logs 
        SET faithfulness = ?, answer_relevancy = ?, context_precision = ?, context_recall = ?
        WHERE id = ?
    ''', (faithfulness, answer_relevancy, context_precision, context_recall, log_id))
    conn.commit()
    conn.close()

# Initialize DB on import
init_db()
