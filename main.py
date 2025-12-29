import os
import requests
import streamlit as st
from dotenv import load_dotenv
from bs4 import BeautifulSoup

from langchain_groq import ChatGroq
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ======================================================
# MUST BE FIRST STREAMLIT COMMAND
# ======================================================
st.set_page_config(
    page_title="RockyBot: News Research Tool 📈",
    layout="wide"
)

# ======================================================
# Environment
# ======================================================
load_dotenv()

# ======================================================
# UI
# ======================================================
st.title("RockyBot: News Research Tool 📈")
st.sidebar.title("Paste News Article URLs")

# ======================================================
# Constants
# ======================================================
AGGREGATORS = [
    "msn.com",
    "news.google.com",
    "finance.yahoo.com",
    "inshorts.com"
]

# ======================================================
# Helper Functions
# ======================================================
def is_aggregator_url(url: str) -> bool:
    return any(site in url.lower() for site in AGGREGATORS)


def is_real_article_url(url: str) -> bool:
    url = url.lower()
    if "msn.com" in url:
        return "/ar-" in url
    if "news.google.com" in url:
        return "/articles/" in url
    if "finance.yahoo.com" in url:
        return "/news/" in url
    if "inshorts.com" in url:
        return True
    return True


def extract_publisher_url(agg_url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(agg_url, headers=headers, timeout=10)
        soup = BeautifulSoup(r.text, "lxml")

        canonical = soup.find("link", rel="canonical")
        if canonical and canonical.get("href"):
            return canonical["href"]

        og = soup.find("meta", property="og:url")
        if og and og.get("content"):
            return og["content"]

    except Exception:
        pass

    return agg_url


def has_real_text(docs) -> bool:
    return docs and len(docs[0].page_content.strip()) > 500


# ======================================================
# Sidebar Inputs
# ======================================================
urls = []
for i in range(3):
    u = st.sidebar.text_input(f"Article URL {i + 1}")
    if u:
        urls.append(u.strip())

process_btn = st.sidebar.button("Process URLs")

# ======================================================
# LLM (Groq)
# ======================================================
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3
)

# ======================================================
# Process URLs
# ======================================================
if process_btn:
    st.session_state.answer = None  # reset old answers

    if not urls:
        st.error("❌ Please provide at least one article URL.")
        st.stop()

    final_urls = []

    for url in urls:
        if not is_real_article_url(url):
            st.warning(f"❌ Skipping non-article URL:\n{url}")
            continue

        if is_aggregator_url(url):
            st.info(f"🔄 Aggregator detected → extracting publisher link\n{url}")
            final_urls.append(extract_publisher_url(url))
        else:
            final_urls.append(url)

    if not final_urls:
        st.error("❌ No valid article URLs found.")
        st.stop()

    st.info("📥 Loading articles...")
    loader = WebBaseLoader(final_urls)
    documents = loader.load()

    if not has_real_text(documents):
        st.error("❌ No readable article content found.")
        st.stop()

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = splitter.split_documents(documents)

    # Embeddings & FAISS
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)

    st.session_state.vectorstore = vectorstore
    st.success("✅ Vector database built successfully")

# ======================================================
# Question Answering (CLEAN)
# ======================================================
query = st.text_input(
    "Question:",
    key="question_input",
    on_change=lambda: st.session_state.pop("answer", None)
)

if query:
    if "vectorstore" not in st.session_state:
        st.error("❌ Please process URLs first.")
        st.stop()

    qa_chain = RetrievalQAWithSourcesChain.from_llm(
        llm=llm,
        retriever=st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
    )

    result = qa_chain.invoke({"question": query})
    st.session_state.answer = result

# ======================================================
# Display Answer (ONLY LATEST)
# ======================================================
if "answer" in st.session_state and st.session_state.answer:
    st.header("Answer")
    st.write(st.session_state.answer["answer"])

    if st.session_state.answer.get("sources"):
        st.subheader("Sources")
        for src in st.session_state.answer["sources"].split("\n"):
            st.write(src)
