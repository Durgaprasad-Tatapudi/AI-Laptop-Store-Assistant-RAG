# AI Laptop Store Assistant (RAG)

An AI-powered Laptop Store Assistant built using **Retrieval-Augmented Generation (RAG)**, **Google Gemini 2.0 Flash**, **Pinecone Vector Database**, **Sentence Transformers**, and **Streamlit**.

The application helps users discover laptops through natural language conversations instead of traditional filtering. It combines semantic search, conversational AI, and vector retrieval to provide personalized laptop recommendations and comparisons.

## Features

* AI-powered conversational laptop assistant
* Retrieval-Augmented Generation (RAG)
* Pinecone Vector Database integration
* Gemini 2.0 Flash LLM
* Semantic laptop search
* Laptop comparison support
* Conversational memory
* Bilingual interactions (English + Telugu)
* Streamlit-based interactive UI
* Smart recommendation scoring

---

## Tech Stack

### Frontend

* Streamlit

### Backend

* Python
* LangChain

### AI / GenAI

* Google Gemini 2.0 Flash
* Sentence Transformers
* Retrieval-Augmented Generation (RAG)

### Vector Database

* Pinecone

### Embeddings

* all-MiniLM-L6-v2

---

## Project Architecture

User Query
↓
Sentence Transformer Embedding
↓
Pinecone Vector Search
↓
Top Relevant Laptop Retrieval
↓
Context Construction
↓
Gemini 2.0 Flash
↓
AI Response

---

## Project Structure

```bash
project/
│
├── app.py
├── rag_agent.py
├── templates.py
├── laptop_store_dataset.json
├── requirements.txt
├── .env
└── README.md
```

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/GenAI-Laptop-Store-Assistant.git

cd GenAI-Laptop-Store-Assistant
```

### 2. Create Virtual Environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_api_key

PINECONE_API_KEY=your_pinecone_api_key
```

---

## Pinecone Setup

1. Create a Pinecone account.
2. Create an index named:

```text
laptop-store
```

3. Configure:

```text
Dimension: 384

Metric: cosine

Cloud: AWS

Region: us-east-1
```

---

## Running the Application

Start Streamlit:

```bash
streamlit run app.py
```

Application will be available at:

```text
http://localhost:8501
```

---

## Example Queries

```text
Suggest a gaming laptop under 80000

Best laptop for coding

Compare Lenovo and HP laptops

Laptop with 16GB RAM and RTX 4050

Best student laptop under 50000
```

---

## Future Enhancements

* RAGAS Evaluation Pipeline
* LLM Evaluation Dashboard
* LangSmith Integration
* Hybrid Search (BM25 + Dense Retrieval)
* Cross Encoder Reranking
* Agentic Tool Calling
* Hallucination Monitoring
* Production Observability

---

## Resume Highlights

* Built an end-to-end RAG-based conversational AI assistant.
* Integrated Gemini 2.0 Flash with Pinecone vector search.
* Implemented semantic retrieval using Sentence Transformers.
* Developed a Streamlit-based e-commerce AI assistant.
* Designed prompt-engineering workflows for grounded responses.

```
```
