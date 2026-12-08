"""
NotebookLM-style app: upload documents, chat with them (with source citations),
and generate summaries, study guides and FAQs.
"""
import io

import streamlit as st
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="My Notebook", page_icon="📓", layout="wide")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 6
MAX_OVERVIEW_CHARS = 60_000

SYSTEM_PROMPT = (
    "You are a research assistant. Answer ONLY using the provided source excerpts. "
    "Cite sources inline using their numbers like [1], [2]. "
    "If the answer is not in the sources, say you couldn't find it in the uploaded documents."
)


# ---------- Document loading ----------
def extract_pages(file):
    """Return a list of (label, text) for an uploaded file."""
    name = file.name
    ext = name.lower().rsplit(".", 1)[-1]
    data = file.getvalue()
    pages = []
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((f"{name} (p.{i})", text))
    elif ext == "docx":
        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        if text.strip():
            pages.append((name, text))
    else:  # txt, md
        text = data.decode("utf-8", errors="ignore")
        if text.strip():
            pages.append((name, text))
    return pages


def chunk_text(label, text):
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append({"label": label, "text": text[start:end].strip()})
        start = end - CHUNK_OVERLAP
        if end >= len(text):
            break
    return [c for c in chunks if c["text"]]


@st.cache_resource(show_spinner="Reading and indexing documents...")
def build_index(files_key, _files):
    chunks = []
    for f in _files:
        for label, text in extract_pages(f):
            chunks.extend(chunk_text(label, text))
    if not chunks:
        return None
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}


def retrieve(index, query, k=TOP_K):
    q = index["vectorizer"].transform([query])
    scores = linear_kernel(q, index["matrix"]).ravel()
    top = scores.argsort()[::-1][:k]
    return [index["chunks"][i] for i in top if scores[i] > 0]


def overview_context(index):
    """Evenly sample chunks across all documents for summaries/guides."""
    chunks = index["chunks"]
    total = sum(len(c["text"]) for c in chunks)
    step = max(1, total // MAX_OVERVIEW_CHARS + 1)
    picked, size = [], 0
    for c in chunks[::step]:
        if size + len(c["text"]) > MAX_OVERVIEW_CHARS:
            break
        picked.append(c)
        size += len(c["text"])
    return picked


def format_context(chunks):
    return "\n\n".join(f"[{i}] Source: {c['label']}\n{c['text']}" for i, c in enumerate(chunks, 1))


# ---------- LLM ----------
def get_secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def call_llm(provider, api_key, model, system, prompt):
    if provider == "Google Gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        return resp.text or ""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


# ---------- Sidebar ----------
with st.sidebar:
    st.title("📓 My Notebook")
    provider = st.selectbox("AI provider", ["Google Gemini", "Anthropic Claude"])
    if provider == "Google Gemini":
        default_model, secret_name = "gemini-2.5-flash", "GEMINI_API_KEY"
    else:
        default_model, secret_name = "claude-sonnet-5-5", "ANTHROPIC_API_KEY"
    model = st.text_input("Model", value=default_model)
    api_key = get_secret(secret_name) or st.text_input(f"{secret_name}", type="password")

    st.divider()
    uploaded = st.file_uploader(
        "Upload sources", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.session_state.setdefault("messages", [])

# ---------- Main ----------
st.header("Chat with your documents")

if not uploaded:
    st.info("Upload one or more PDF, DOCX, TXT or MD files in the sidebar to get started.")
    st.stop()
if not api_key:
    st.warning("Enter your API key in the sidebar (or add it to Streamlit secrets).")
    st.stop()

files_key = tuple((f.name, f.size) for f in uploaded)
index = build_index(files_key, uploaded)
if index is None:
    st.error("Couldn't extract any text. Scanned PDFs (images) aren't supported.")
    st.stop()
st.caption(f"Indexed {len(uploaded)} file(s) · {len(index['chunks'])} passages")

# Quick generators
st.subheader("Quick actions")
actions = {
    "📝 Summary": "Write a clear, well-structured summary of these documents with key points.",
    "🎓 Study guide": "Create a study guide: key concepts, definitions, and 10 quiz questions with answers.",
    "❓ FAQ": "Generate a FAQ of the 8 most important questions and answers from these documents.",
    "📋 Briefing": "Write a one-page briefing document: purpose, main findings, and recommended takeaways.",
}
cols = st.columns(len(actions))
for col, (label, instruction) in zip(cols, actions.items()):
    if col.button(label, use_container_width=True):
        ctx = overview_context(index)
        with st.spinner("Generating..."):
            try:
                answer = call_llm(
                    provider, api_key, model, SYSTEM_PROMPT,
                    f"{instruction}\n\nSources:\n{format_context(ctx)}",
                )
            except Exception as e:
                answer = f"Error: {e}"
        st.session_state.messages.append({"role": "user", "content": label})
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": ctx[:TOP_K]})

st.divider()

# Chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(m["sources"], 1):
                    st.markdown(f"**[{i}] {s['label']}**")
                    st.caption(s["text"][:400] + "...")

# Chat input
if question := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    hits = retrieve(index, question)
    history = "\n".join(
        f"{m['role'].title()}: {m['content'][:500]}" for m in st.session_state.messages[-7:-1]
    )
    prompt = (
        f"Conversation so far:\n{history}\n\n"
        f"Source excerpts:\n{format_context(hits)}\n\nQuestion: {question}"
    )
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = call_llm(provider, api_key, model, SYSTEM_PROMPT, prompt)
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
        with st.expander("Sources"):
            for i, s in enumerate(hits, 1):
                st.markdown(f"**[{i}] {s['label']}**")
                st.caption(s["text"][:400] + "...")
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})
