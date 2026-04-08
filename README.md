# Debales AI Assistant Chatbot

An intelligent AI chatbot built with **LangGraph** that answers questions about **Debales AI** using **RAG (Retrieval-Augmented Generation)** and uses a **SERP API** tool for external queries.

## 🏗️ Architecture

```
User Query → LangGraph Agent
                  │
            ┌─────┴─────┐
            │  Router    │  (Classifies query as debales/external/mixed)
            └─────┬─────┘
                  │
        ┌─────────┼─────────┐
        ▼         ▼         ▼
   [RAG Node]  [SERP Node] [Both]
        │         │         │
        └─────────┼─────────┘
                  ▼
          [Generate Node]  (Produces final response)
                  │
                  ▼
          Final Response
```

### Components

| Component | Description |
|---|---|
| **Router Node** | Uses LLM to classify queries into `debales`, `external`, or `mixed` |
| **RAG Node** | Retrieves relevant chunks from FAISS vector store built from Debales AI website |
| **SERP Node** | Calls Google Search via SerpAPI for external queries |
| **Generate Node** | Combines context + LLM to produce accurate, non-hallucinated responses |

### Tech Stack

- **LangGraph** — Workflow orchestration
- **LangChain** — LLM integration & document processing
- **FAISS** — Vector similarity search
- **OpenAI GPT-4o-mini** — LLM for classification & generation
- **OpenAI text-embedding-3-small** — Document embeddings
- **SerpAPI** — Google Search API
- **Streamlit** — Web UI
- **BeautifulSoup** — Web scraping

## 📁 Project Structure

```
debales-ai-chatbot/
├── .env.example          # Template for API keys
├── .env                  # Your API keys (create this)
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── app.py                # Streamlit web UI
├── cli.py                # CLI interface
├── scraper.py            # Website scraper
├── knowledge_base.py     # FAISS vector store builder
├── graph.py              # LangGraph workflow
├── nodes.py              # Node functions (router, rag, serp, generate)
├── tools.py              # SERP API tool
├── config.py             # Configuration & env loading
└── data/
    └── debales_content.json  # Pre-scraped website content
```

## 🚀 Setup Instructions

### 1. Prerequisites

- Python 3.10+
- OpenAI API key ([platform.openai.com](https://platform.openai.com))
- SerpAPI API key ([serpapi.com](https://serpapi.com) — free tier: 100 searches/month)

### 2. Install Dependencies

```bash
cd debales-ai-chatbot
pip install -r requirements.txt
```

### 3. Configure API Keys

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your actual API keys
# OPENAI_API_KEY=sk-...
# SERPAPI_API_KEY=...
```

### 4. Build the Knowledge Base

The pre-scraped data is included in `data/debales_content.json`. The vector store is built automatically on first run.

To re-scrape the website (optional):
```bash
python scraper.py
```

To manually rebuild the vector store:
```bash
python knowledge_base.py
```

### 5. Run the Chatbot

**Streamlit Web UI (Recommended):**
```bash
streamlit run app.py
```

**CLI Mode:**
```bash
python cli.py
```

## 💬 Example Prompts and Outputs

### 1. Debales AI Query (→ RAG)

**Prompt:** `What does Debales AI do?`

**Output:**
> Debales AI is an autonomous logistics automation platform that provides AI agents for supply chain operations. It works across Email, Chat, SMS, and WhatsApp to automate customer communication, process orders 40% faster, save 5+ hours a day, and help businesses scale without hiring additional staff. The platform features four specialized AI agents with one shared brain that handle customers, shipments, and workflows across every channel, 24/7.
>
> 📌 Route: debales | Source: RAG (Debales AI Knowledge Base)

### 2. External Query (→ SERP API)

**Prompt:** `What is the capital of France?`

**Output:**
> The capital of France is **Paris**. Paris is the largest city in France and serves as the country's political, economic, and cultural center.
>
> 📌 Route: external | Source: SERP API (Google Search)

### 3. Mixed Query (→ Both RAG + SERP)

**Prompt:** `How does Debales AI compare to other logistics AI platforms?`

**Output:**
> Based on the available information, Debales AI distinguishes itself in the logistics AI space with several key differentiators:
>
> **Debales AI's Strengths:**
> - Resolves 70%+ of logistics support inquiries autonomously
> - Works across multiple channels (Email, Chat, SMS, WhatsApp)
> - Integrates with 40+ TMS, WMS, and ERP systems
> - Offers specialized agents for freight brokers, 3PLs, and carriers
> - Provides the Messometer for AI-readiness assessment
>
> 📌 Route: mixed | Sources: RAG + SERP API

### 4. Unknown Query (→ No Hallucination)

**Prompt:** `What is Debales AI's pricing?`

**Output:**
> I don't have specific pricing information for Debales AI in my knowledge base. The available information focuses on their features, integrations, and case studies. For accurate pricing details, I recommend visiting [debales.ai](https://debales.ai) or contacting them at support@debales.ai.
>
> 📌 Route: debales | Source: RAG (Debales AI Knowledge Base)

## 🔀 Routing Logic

| Query Type | Example | Tool Used |
|---|---|---|
| Debales AI related | "What AI agents does Debales offer?" | RAG (Knowledge Base) |
| External/General | "What is machine learning?" | SERP API (Google Search) |
| Mixed/Comparison | "How does Debales compare to competitors?" | Both RAG + SERP |
| Unknown | "What is Debales AI's secret algorithm?" | RAG → honest "I don't know" |

## 📊 Evaluation Criteria

| Criteria | Implementation |
|---|---|
| ✅ Correct routing (RAG vs tool) | LLM-based router with keyword fallback |
| ✅ Quality of scraping and retrieval | BeautifulSoup scraper + FAISS vector store |
| ✅ Proper use of SERP API | SerpAPI Google Search with result formatting |
| ✅ LangGraph workflow clarity | Clean StateGraph with conditional routing |
| ✅ Code quality | Modular, documented, type-hinted Python |
| ✅ Reliability (no hallucination) | Anti-hallucination system prompt + context-only answers |

## 🛠️ Tech Details

- **LLM**: OpenAI GPT-4o-mini (fast, cost-effective)
- **Embeddings**: text-embedding-3-small (1536 dimensions)
- **Vector Store**: FAISS (CPU-based, fast similarity search)
- **Chunk Size**: 800 chars with 200 char overlap
- **Top-K Retrieval**: 4 relevant chunks per query

## 📝 License

This project was created as part of the Debales AI Intern Assignment.
