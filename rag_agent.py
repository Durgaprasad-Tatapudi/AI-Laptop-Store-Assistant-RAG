"""
Evaluation-Driven RAG Agent for the AI Laptop Store Assistant.
Includes Pinecone Vector Search, Cross-Encoder Reranking, Agentic Tools,
and SQLite Observability.
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from templates import build_gemini_system_prompt, format_chat_history
from observability.logger import app_logger, retrieval_logger
from observability.metrics_store import log_interaction
from tools.filter_tools import get_all_tools
from langsmith_config import setup_langsmith

# Enable LangSmith tracing
setup_langsmith()

# ──────────────────────────────────────────────
# LOAD ENVIRONMENT
# ──────────────────────────────────────────────

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "laptop-store")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "laptop_store_dataset.json"

# ──────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────

def load_laptops():
    if not DATASET_PATH.exists():
        app_logger.error(f"Dataset not found at {DATASET_PATH}")
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        app_logger.info(f"Loaded {len(data)} laptop records from dataset.")
        return data

def laptop_to_text(laptop):
    return (
        f"{laptop.get('brand', '')} {laptop.get('laptop_name', '')} laptop with {laptop.get('processor', '')} processor, "
        f"{laptop.get('ram', '')} RAM, {laptop.get('storage', '')} storage, price {(laptop.get('price', ''))}, category {laptop.get('category', '')} laptop."
    )

# ──────────────────────────────────────────────
# LAPTOP STORE AGENT
# ──────────────────────────────────────────────

class LaptopStoreAgent:
    def __init__(self):
        self.laptops = load_laptops()

        app_logger.info("Loading Embedding Model...")
        model_name = EMBEDDING_MODEL.replace("sentence-transformers/", "")
        self.model = SentenceTransformer(model_name)
        
        app_logger.info("Loading Cross-Encoder Reranker...")
        self.reranker = CrossEncoder(RERANKER_MODEL)

        app_logger.info("Initializing Pinecone...")
        self.pc = Pinecone(api_key=PINECONE_API_KEY)

        existing_indexes = [i["name"] for i in self.pc.list_indexes()]
        if PINECONE_INDEX_NAME not in existing_indexes:
            app_logger.info(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
            self.pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        self.index = self.pc.Index(PINECONE_INDEX_NAME)
        self._upsert_laptops()
        self._store_metadata = self._build_store_metadata()
        
        app_logger.info("Initializing Gemini LLM with Tools...")
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3  # Lowered to 0.3 for anti-hallucination
        )
        
        # Agentic Improvements: Bind filter tools to the LLM
        self.llm_with_tools = self.llm.bind_tools(get_all_tools())

    def _build_store_metadata(self) -> dict:
        prices = [l.get("price", 0) for l in self.laptops if isinstance(l.get("price"), (int, float))]
        return {
            "min_price": min(prices) if prices else 40000,
            "max_price": max(prices) if prices else 120000,
            "brands": sorted(set(l.get("brand", "") for l in self.laptops if l.get("brand"))),
            "categories": sorted(set(l.get("category", "") for l in self.laptops if l.get("category"))),
        }

    def _upsert_laptops(self):
        if not self.laptops:
            return
            
        stats = self.index.describe_index_stats()
        total_vectors = getattr(stats, 'total_vector_count', 0)
        if total_vectors is None or total_vectors == 0:
             total_vectors = stats.get('total_vector_count', 0) if isinstance(stats, dict) else 0

        if total_vectors >= len(self.laptops):
            app_logger.info(f"Data already loaded in Pinecone (Vectors: {total_vectors}).")
            return

        app_logger.info("Generating embeddings and upserting vectors into Pinecone...")
        batch_size = 50
        inserted_count = 0
        for i in range(0, len(self.laptops), batch_size):
            batch = self.laptops[i : i + batch_size]
            vectors = []
            for j, laptop in enumerate(batch):
                text = laptop_to_text(laptop)
                embedding = self.model.encode(text).tolist()
                laptop_id = f"laptop_{i+j}"
                metadata = {
                    "laptop_name": laptop.get("laptop_name", ""),
                    "brand": laptop.get("brand", ""),
                    "processor": laptop.get("processor", ""),
                    "ram": laptop.get("ram", ""),
                    "storage": laptop.get("storage", ""),
                    "gpu": laptop.get("gpu", ""),
                    "price": str(laptop.get("price", "")),
                    "category": laptop.get("category", ""),
                }
                vectors.append((laptop_id, embedding, metadata))

            self.index.upsert(vectors=vectors)
            inserted_count += len(vectors)
            
        app_logger.info(f"Successfully inserted {inserted_count} vectors.")

    def _hybrid_retrieval(self, query: str, top_k: int = 15):
        """
        Future-ready hybrid retrieval.
        Currently performs dense retrieval, but architected to accept sparse (BM25) fusion.
        """
        query_vector = self.model.encode(query).tolist()
        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )
        return results.get("matches", getattr(results, "matches", []))

    def ask(self, query: str, chat_history: list = None, eval_mode: bool = False) -> str:
        """
        Process a user query using Two-Stage Retrieval (Pinecone + CrossEncoder reranking),
        Agentic Tools, and strict Gemini grounding.
        If eval_mode is True, returns (response, contexts).
        """
        start_time = time.time()
        if chat_history is None:
            chat_history = []

        retrieval_logger.info(f"Query: '{query}'")

        # 1. Stage 1 Retrieval (Dense)
        matches = self._hybrid_retrieval(query, top_k=15)
        
        # 2. Stage 2 Reranking (Cross-Encoder)
        reranked_contexts = []
        raw_contexts = []
        if matches:
            pairs = []
            for m in matches:
                meta = m.metadata if hasattr(m, 'metadata') else m.get('metadata', {})
                text_rep = f"{meta.get('brand', '')} {meta.get('laptop_name', '')} with {meta.get('processor', '')}, {meta.get('ram', '')} RAM, {meta.get('price', '')} INR"
                pairs.append([query, text_rep])
                raw_contexts.append(meta)
                
            scores = self.reranker.predict(pairs)
            
            # Combine scores with metadata and sort
            scored_matches = list(zip(scores, raw_contexts))
            scored_matches.sort(key=lambda x: x[0], reverse=True)
            
            # Take top 8 after reranking
            top_scored = scored_matches[:8]
            
            context_str = ""
            for i, (score, m) in enumerate(top_scored, 1):
                reranked_contexts.append(m)
                context_str += (
                    f"Option {i}:\n"
                    f"  Laptop: {m.get('brand', '')} {m.get('laptop_name', '')}\n"
                    f"  Processor: {m.get('processor', '')}\n"
                    f"  RAM: {m.get('ram', '')}\n"
                    f"  Storage: {m.get('storage', '')}\n"
                    f"  GPU: {m.get('gpu', 'Integrated')}\n"
                    f"  Price: ₹{m.get('price', 'N/A')}\n"
                    f"  Category: {m.get('category', '')}\n"
                    f"  Rerank Score: {score:.2f}\n\n"
                )
        else:
            context_str = ""

        # Build prompt
        history_str = format_chat_history(chat_history)
        system_prompt = build_gemini_system_prompt(self._store_metadata)
            
        user_message_content = f"""═══ CUSTOMER'S CURRENT QUERY ═══
{query}

═══ CONVERSATION HISTORY ═══
{history_str if history_str else "(First message — no history yet)"}

═══ RETRIEVED LAPTOPS FROM STORE INVENTORY ═══
{context_str if context_str else "(No close matches found in store — guide the customer to alternatives!)"}

═══ YOUR TASK ═══
Respond to the customer as a REAL SALESPERSON following ALL the rules in your instructions.
"""

        messages = [SystemMessage(content=system_prompt)]
        recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
        for msg in recent_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=user_message_content))

        # Call LLM
        failed = False
        try:
            # We use llm_with_tools to allow agentic behavior
            response = self.llm_with_tools.invoke(messages)
            
            # Check if tools were called
            if hasattr(response, 'tool_calls') and response.tool_calls:
                # If tool called, execute tools (simplified sync execution)
                tool_results = []
                tool_map = {t.name: t for t in get_all_tools()}
                for tc in response.tool_calls:
                    if tc['name'] in tool_map:
                        tool_res = tool_map[tc['name']].invoke(tc['args'])
                        tool_results.append(f"Tool {tc['name']} returned: {tool_res}")
                
                # Append tool results and call LLM again to finalize answer
                messages.append(response)
                messages.append(HumanMessage(content="\\n".join(tool_results)))
                final_response = self.llm.invoke(messages).content
            else:
                final_response = response.content
                
        except Exception as e:
            app_logger.error(f"Gemini generation failed: {e}")
            failed = True
            final_response = f"🙏 Sorry sir, oka technical issue vachindi! Please malli try cheyyandi. (Error: {str(e)})"

        latency = (time.time() - start_time) * 1000
        
        # Observability Hook
        log_interaction(
            user_question=query,
            retrieved_contexts=reranked_contexts,
            response=final_response,
            latency_ms=latency,
            retrieval_score=float(top_scored[0][0]) if matches else 0.0,
            failed_query=failed
        )

        if eval_mode:
            return final_response, reranked_contexts
            
        return final_response

    # UI Helpers
    def _calculate_score(self, laptop) -> int:
        score = 0
        ram = str(laptop.get("ram", "")).lower()
        proc = str(laptop.get("processor", "")).lower()
        storage = str(laptop.get("storage", "")).lower()
        gpu = str(laptop.get("gpu", "")).lower()
        if "16gb" in ram or "32gb" in ram: score += 2
        if "i7" in proc or "ryzen 7" in proc: score += 2
        if "ssd" in storage: score += 1
        if "rtx" in gpu or "gtx" in gpu or "rx" in gpu: score += 1
        return score

    def get_top_recommended(self, limit=4):
        scored_laptops = []
        for l in self.laptops:
            score = self._calculate_score(l)
            scored_laptops.append((score, l))
        scored_laptops.sort(key=lambda x: x[0], reverse=True)
        return [l[1] for l in scored_laptops[:limit]]

    def get_laptops_by_category(self, category_keyword, limit=4):
        matches = [l for l in self.laptops if category_keyword.lower() in str(l.get("category", "")).lower()]
        return matches[:limit]
        
    def get_all_laptops(self): return self.laptops
    def get_brands(self): return sorted(set(l.get("brand") for l in self.laptops if "brand" in l))
    def get_categories(self): return sorted(set(l.get("category") for l in self.laptops if "category" in l))
    def get_ram_options(self): return sorted(set(l.get("ram") for l in self.laptops if "ram" in l))
    def get_price_range(self):
        prices = [l.get("price") for l in self.laptops if "price" in l and isinstance(l["price"], (int, float))]
        if not prices: return 0, 100000
        return min(prices), max(prices)
