"""Chat with your PDFs, fully on your own computer (Ollama + Chroma + Streamlit)."""
import os
import re

import chromadb
import ollama
import streamlit as st
from pypdf import PdfReader

LLM = "qwen3.5:2b"  # use "qwen3.5:4b" for better answers (slower)
EMBED = "nomic-embed-text"
NOT_FOUND = "I could not find that in your documents."


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_or_create_collection("pdfs", metadata={"hnsw:space": "cosine"})


def split_text(text, size=1000, overlap=200):
    text = " ".join(text.split())
    if not text:
        return []
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]


def add_pdf(file):
    chunks, metas, ids = [], [], []
    for page_no, page in enumerate(PdfReader(file).pages, start=1):
        for n, chunk in enumerate(split_text(page.extract_text() or "")):
            chunks.append(chunk)
            metas.append({"source": file.name, "page": page_no})
            ids.append(f"{file.name}-{page_no}-{n}")
    if not chunks:
        return 0
    vectors = []
    for i in range(0, len(chunks), 32):
        batch = [f"search_document: {c}" for c in chunks[i:i + 32]]
        vectors.extend(ollama.embed(model=EMBED, input=batch)["embeddings"])
    collection = get_collection()
    collection.delete(where={"source": file.name})  # replace an older copy
    collection.add(ids=ids, documents=chunks, metadatas=metas, embeddings=vectors)
    return len(chunks)


STOPWORDS = set("who what when where why how the is are was were does did can about tell "
                "me of in on for and with this that his her their you please".split())


def keyword_search(question, k):
    """Find chunks that contain the words of the question, such as a person's name."""
    words = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 1} - STOPWORDS
    data = get_collection().get(include=["documents", "metadatas"])
    scored = []
    for doc, meta in zip(data["documents"], data["metadatas"]):
        found = words & set(re.findall(r"\w+", f"{meta['source']} {doc}".lower().replace("_", " ")))
        if found:
            scored.append((len(found), doc, meta))
    scored.sort(key=lambda x: (-x[0], x[2]["page"]))
    return [(doc, meta) for _, doc, meta in scored[:k]]


def search(question, k=4):
    """Combine exact word matches with search by meaning."""
    vector = ollama.embed(model=EMBED, input=f"search_query: {question}")["embeddings"][0]
    result = get_collection().query(query_embeddings=[vector], n_results=k)
    by_meaning = list(zip(result["documents"][0], result["metadatas"][0]))
    hits, seen = [], set()
    for doc, meta in keyword_search(question, 3) + by_meaning:
        if doc not in seen:
            seen.add(doc)
            hits.append((doc, meta))
    return hits[:k]


def answer(question, hits):
    context = "\n\n".join(f"[{m['source']}, page {m['page']}]\n{d}" for d, m in hits)
    system = (
        "You answer questions about the user's documents using the context below. "
        "Questions may be short or informal. For 'who is X' or 'what is X', summarize "
        "what the context says about X, such as role, studies, work and skills. "
        "Do not invent facts. Only if the context says nothing related, reply exactly: "
        f"{NOT_FOUND}\n\nContext:\n{context}"
    )
    stream = ollama.chat(
        model=LLM,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": question}],
        options={
            "temperature": 0.1,
            "num_ctx": 2048,  # less memory
            "num_predict": 300,  # shorter answers finish sooner
            "num_thread": max(1, (os.cpu_count() or 4) // 2),  # leave CPU for Windows
        },
        keep_alive="5m",  # free the memory after 5 idle minutes
        think=False,  # answer directly instead of reasoning first
        stream=True,
    )
    for part in stream:
        yield part["message"]["content"]


st.title("Chat with your PDFs")

with st.sidebar:
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to library", disabled=not files):
        for f in files:
            with st.spinner(f"Reading {f.name}..."):
                try:
                    count = add_pdf(f)
                except Exception as e:
                    st.error(f"{f.name}: {e}")
                    continue
            if count:
                st.success(f"{f.name}: {count} chunks added")
            else:
                st.warning(f"{f.name}: no text found (it may be a scanned PDF)")

history = st.session_state.setdefault("history", [])
for role, text in history:
    st.chat_message(role).markdown(text)

if question := st.chat_input("Ask about your documents"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            if get_collection().count() == 0:
                reply = "Upload a PDF and click 'Add to library' first."
                st.markdown(reply)
            else:
                hits = search(question)
                reply = st.write_stream(answer(question, hits))
                with st.expander("Text the app searched"):
                    for doc, meta in hits:
                        st.caption(f"{meta['source']}, page {meta['page']}")
                        st.text(doc)
                if NOT_FOUND not in reply:
                    pages = sorted({(m["source"], m["page"]) for _, m in hits})
                    sources = "\n\nPages searched: " + "; ".join(f"{s}, p. {p}" for s, p in pages)
                    st.markdown(sources)
                    reply += sources
            history.extend([("user", question), ("assistant", reply)])
        except Exception as e:
            st.error(f"Something went wrong. Check that Ollama is running. Details: {e}")
