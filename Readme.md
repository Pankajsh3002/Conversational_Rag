# Conversational RAG

A conversational Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit** and **LangChain**. Load a document — from a URL or by uploading a PDF — and chat with it. The bot remembers earlier turns in the conversation, so follow-up questions ("what about clause 3?") are understood in context rather than treated as one-off queries.

**Live demo:** https://conversationalrag-document.streamlit.app/

## Features

- **Two document sources** — paste a URL (PDF link or web page) or upload a PDF directly from your machine.
- **Conversational memory** — chat history is used to rewrite follow-up questions into standalone queries before retrieval, and is fed back to the model when generating answers.
- **Pluggable chat providers** — switch between **Google Gemini** and **NVIDIA NIM** models from the sidebar.
- **Local embeddings** — uses `sentence-transformers/all-MiniLM-L6-v2` via Hugging Face, so no embedding API key or quota is required.
- **FAISS vector store** for similarity search, with adjustable chunking.
- **Source inspection** — expand "Document similarity search results" under any answer to see exactly which chunks were retrieved.

## Tech stack

- [Streamlit](https://streamlit.io/) — UI
- [LangChain](https://python.langchain.com/) — orchestration (`langchain-classic`, `langchain-text-splitters`, `langchain-community`)
- [FAISS](https://github.com/facebookresearch/faiss) — vector store
- [Hugging Face `sentence-transformers`](https://www.sbert.net/) — local embeddings
- [Google Gemini](https://ai.google.dev/) / [NVIDIA NIM](https://build.nvidia.com/) — chat models

## Getting started

### 1. Clone the repo

```bash
git clone https://github.com/Pankajsh3002/Conversational_Rag.git
cd Conversational_Rag
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt
```

### 3. Get API keys

You only need a key for the provider you plan to use:

- **Google Gemini** — [Google AI Studio](https://aistudio.google.com/app/apikey)
- **NVIDIA NIM** — [build.nvidia.com](https://build.nvidia.com/) (generate a key prefixed `nvapi-`)

Keys are entered directly in the app sidebar at runtime — no `.env` file required.

### 4. Run the app

```bash
streamlit run main.py
```

## Usage

1. In the sidebar, choose a **Chat Provider** and paste in the matching API key.
2. Pick a **Chat Model** and adjust **Temperature** if needed.
3. Under "1. Load a document," choose **URL** or **Upload PDF** and load your source. Click **Create Vector Embeddings** — the first run also downloads the local embedding model (~90 MB).
4. Chat with the document under "2. Chat with the document." Each answer includes an expandable panel showing the retrieved chunks it was based on.
5. Use **Clear chat history** in the sidebar to start a fresh conversation without reloading the document.

## Supported models

**Google Gemini**

| Display name | Model ID |
|---|---|
| Gemini 3.1 Flash Lite | `gemini-3.1-flash-lite` |

**NVIDIA NIM**

| Display name | Model ID |
|---|---|
| GLM 5.2 | `z-ai/glm-5.2` |
| Gemma Deffusion 26b | `google/diffusiongemma-26b-a4b-it` |
| Kimi 2.6 | `kimi-k2.6` |

> **Note:** Model catalogs on both providers change fairly often. If a model call times out or errors, verify the model ID is still live — for Gemini check the [Google AI docs](https://ai.google.dev/gemini-api/docs/models), for NIM check [build.nvidia.com/models](https://build.nvidia.com/models?label=Chat) and filter by "Free Endpoint" for models callable on the free tier.

## Project structure

```
Conversational_Rag/
├── main.py            # Streamlit app
├── requirements.txt   # Python dependencies
└── README.md
```

## Known limitations

- Chat history is stored in Streamlit's `session_state`, so it resets on page reload and isn't shared across users/sessions — fine for local/demo use, not for a persistent multi-user deployment.
- Only PDF uploads are supported for local files; URLs can point to a PDF or a general web page.

