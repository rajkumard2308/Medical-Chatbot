# 🩺 AI Medical Assistant -- RAG Chatbot

A Retrieval-Augmented Generation (RAG) based Medical Chatbot built
using:

-   LangChain
-   Groq LLaMA 3.1 (llama-3.1-8b-instant)
-   FAISS Vector Database
-   HuggingFace Embeddings
-   Streamlit UI

This application answers medical questions strictly from a custom
knowledge base using vector search + LLM reasoning.

------------------------------------------------------------------------

## 🚀 Features

-   Retrieval-Augmented Generation (RAG)
-   FAISS vector database
-   HuggingFace sentence-transformer embeddings
-   Groq LLM integration
-   Custom medical prompt template
-   Chat-style Streamlit UI
-   Source document display
-   Session-based chat history
-   Cached vectorstore & LLM chain

------------------------------------------------------------------------

## 🏗️ Project Architecture

User Question\
→ Streamlit UI\
→ FAISS Retriever\
→ Top-K Documents\
→ Custom Prompt\
→ Groq LLM\
→ Final Answer

------------------------------------------------------------------------

## 📂 Project Structure
```bash
medical-rag-chatbot/
│
├── app.py
├── vectorstore/
│   └── db_faiss/
├── .env
├── requirements.txt
└── README.md
```
------------------------------------------------------------------------

## ⚙️ Installation

### 1. Clone Repository

git clone https://github.com/rajkumard2308/medical-rag-chatbot.git\
cd medical-rag-chatbot

### 2. Create Virtual Environment

python -m venv venv\
source venv/bin/activate (Mac/Linux)\
venv`\Scripts`{=tex}`\activate      `{=tex}(Windows)

### 3. Install Dependencies

pip install -r requirements.txt

------------------------------------------------------------------------

## 🔐 Environment Variables

Create a .env file:

GROQ_API_KEY=your_groq_api_key_here

------------------------------------------------------------------------

## ▶️ Run the Application

streamlit run app.py

App runs at: http://localhost:8501

------------------------------------------------------------------------

## 🧠 How It Works

1.  Documents are embedded using:
    sentence-transformers/all-MiniLM-L6-v2\
2.  FAISS retrieves top 3 relevant chunks\
3.  Custom prompt restricts hallucination\
4.  Groq LLaMA model generates final answer

------------------------------------------------------------------------

## ⚠️ Disclaimer

This chatbot: - Does NOT provide prescriptions - Does NOT replace
medical professionals - Provides informational answers only

------------------------------------------------------------------------

## 🧑‍💻 Author

Raj Kumar\
M.Tech -- IIT Roorkee\
Generative AI & RAG Engineer

------------------------------------------------------------------------

## 📜 License

MIT License
