import os
import tempfile
import time

import requests
import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader

st.set_page_config(page_title="RAG Document Q&A Chatbot", layout="wide")
st.title("RAG Document Q&A Chatbot")

# ---------------- Sidebar: provider + API keys + model settings ----------------
st.sidebar.title("Settings")

provider = st.sidebar.selectbox("Chat Provider", ["Google Gemini", "NVIDIA NIM"])

google_api_key = st.sidebar.text_input("Google API Key", type="password")
nvidia_api_key = st.sidebar.text_input("NVIDIA NIM API Key", type="password")


## gemini Model
google_chat_model_options = {
    "Gemini 3.1 Flash Lite": "gemini-3.1-flash-lite",

}

## Nvidia Model
nvidia_chat_model_options = {
    "GLM 5.2": "z-ai/glm-5.2",
    "Gemma Deffusion 26b": "google/diffusiongemma-26b-a4b-it",
    "Kimi 2.6":"kimi-k2.6"
}

if provider == "Google Gemini":
    selected_chat_model = st.sidebar.selectbox("Chat Model", list(google_chat_model_options.keys()))
    chat_model_id = google_chat_model_options[selected_chat_model]
    active_api_key = google_api_key
else:
    selected_chat_model = st.sidebar.selectbox("Chat Model", list(nvidia_chat_model_options.keys()))
    chat_model_id = nvidia_chat_model_options[selected_chat_model]
    active_api_key = nvidia_api_key

## Use small model for embeddings
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.5)


st.sidebar.divider()
if st.sidebar.button("Clear chat history"):
    st.session_state.chat_history = []
    st.rerun()


def get_chat_llm():
    if provider == "Google Gemini":
        return ChatGoogleGenerativeAI(
            model=chat_model_id,
            google_api_key=active_api_key,
            temperature=temperature,
            
        )
    else:
        return ChatNVIDIA(
            model=chat_model_id,
            nvidia_api_key=active_api_key,
            temperature=temperature,
            
        )


@st.cache_resource(show_spinner=False)
def get_embeddings():
    # Chache for re-runs
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_ID)


# ---------------- Prompts ----------------
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         "Given a chat history and the latest user question which might reference "
         "context in the chat history, formulate a standalone question which can be "
         "understood without the chat history. Do NOT answer the question, just "
         "reformulate it if needed and otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# 2) Answers the question using retrieved context + chat history.
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful assistant answering questions about the loaded document(s).\n"
         "Answer the question based on the context below only.\n"
         "Provide a concise and accurate answer. If the answer is not present in the "
         "context, respond with \"I don't know.\"\n\n<context>\n{context}\n</context>"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


# ---------------- Document loading + embedding ----------------
def load_document_from_url(url: str):
    """Download a document from a URL and return a list of langchain Documents."""
    if url.lower().split("?")[0].endswith(".pdf"):
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(response.content)
            tmp_path = tmp_file.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            os.unlink(tmp_path)
        return docs
    else:
        loader = WebBaseLoader(url)
        return loader.load()


def load_document_from_upload(uploaded_file):
    """Save an uploaded PDF to a temp file, load it, then clean up."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        os.unlink(tmp_path)
    return docs


def create_vector_embedding(docs):
    embeddings = get_embeddings()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    final_documents = text_splitter.split_documents(docs)
    st.session_state.vectors = FAISS.from_documents(final_documents, embeddings)
    st.session_state.doc_count = len(final_documents)


# ---------------- UI ----------------
st.subheader("1. Load a document")

source_type = st.radio("Document source", ["URL", "Upload PDF"], horizontal=True)

doc_url = ""
uploaded_file = None

if source_type == "URL":
    doc_url = st.text_input("Document URL (PDF link or web page)", placeholder="https://example.com/paper.pdf")
else:
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if st.button("Create Vector Embeddings"):
    if source_type == "URL" and not doc_url.strip():
        st.warning("Please enter a document URL.")
    elif source_type == "Upload PDF" and uploaded_file is None:
        st.warning("Please upload a PDF file.")
    else:
        with st.spinner("Loading, splitting, and embedding document (first run downloads the embedding model, ~90MB)..."):
            try:
                if source_type == "URL":
                    docs = load_document_from_url(doc_url)
                else:
                    docs = load_document_from_upload(uploaded_file)
                create_vector_embedding(docs)
                st.session_state.chat_history = []  
                st.success(f"Vector embeddings created successfully! ({st.session_state.doc_count} chunks)")
            except Exception as e:
                st.error(f"Failed to create embeddings: {e}")

# ---------------- UI: conversational chat ----------------
st.subheader("2. Chat with the document")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of HumanMessage / AIMessage

# Render previous turns
for msg in st.session_state.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

user_input = st.chat_input("Ask a question about the document...")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    if not active_api_key:
        with st.chat_message("assistant"):
            st.error(f"Please enter your {provider} API Key in the sidebar.")
    elif "vectors" not in st.session_state:
        with st.chat_message("assistant"):
            st.error("Please load and embed a document first.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                try:
                    llm = get_chat_llm()
                    retriever = st.session_state.vectors.as_retriever()

                    history_aware_retriever = create_history_aware_retriever(
                        llm, retriever, contextualize_q_prompt
                    )
                    document_chain = create_stuff_documents_chain(llm, qa_prompt)
                    retrieval_chain = create_retrieval_chain(history_aware_retriever, document_chain)

                    start = time.process_time()
                    response = retrieval_chain.invoke(
                        {
                            "input": user_input,
                            "chat_history": st.session_state.chat_history,
                        }
                    )
                    elapsed = time.process_time() - start

                    answer = response["answer"]
                    st.write(answer)
                    st.caption(f"Response generated in {elapsed:.2f}s")

                    with st.expander("Document similarity search results"):
                        context_docs = response.get("context", [])
                        for i, doc in enumerate(context_docs):
                            st.write(f"Document {i + 1}:")
                            st.write(doc.page_content)
                            st.write("---")

                    # Persist the turn so follow-up questions have context
                    st.session_state.chat_history.append(HumanMessage(content=user_input))
                    st.session_state.chat_history.append(AIMessage(content=answer))
                except Exception as e:
                    st.error(f"Failed to fetch response: {e}")