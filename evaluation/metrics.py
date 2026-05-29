from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas import evaluate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

def get_ragas_metrics():
    # Because standard Ragas expects OpenAI by default, we configure it to use Gemini 
    # to evaluate its own outputs, saving the user from needing an OpenAI key.
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
    # Ragas needs embeddings for some metrics (like answer relevancy)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Init metrics
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]
    
    # Since Ragas 0.1.X, you can pass llm and embeddings to evaluate directly
    return metrics, llm, embeddings
