
import os
import hashlib
from io import BytesIO

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Chat with your PDF",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat with your PDF")
st.caption(
    "Upload a PDF, select an AI model, and ask questions "
    "about its contents."
)


# --------------------------------------------------
# GROQ API CONFIGURATION
# --------------------------------------------------

def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.getenv("GROQ_API_KEY")


api_key = get_api_key()

if not api_key:
    st.error(
        "Groq API key not found. Add GROQ_API_KEY "
        "to Streamlit Secrets or your environment variables."
    )
    st.stop()

client = Groq(api_key=api_key)


# --------------------------------------------------
# FETCH AVAILABLE GROQ MODELS
# --------------------------------------------------

@st.cache_data(ttl=300)
def get_models(key):
    groq_client = Groq(api_key=key)
    response = groq_client.models.list()

    excluded = (
        "whisper", "speech", "tts", "guard",
        "embed", "audio", "playai"
    )

    models = [
        model.id
        for model in response.data
        if not any(term in model.id.lower() for term in excluded)
    ]

    return sorted(models)


# --------------------------------------------------
# PDF TEXT EXTRACTION
# --------------------------------------------------

def extract_pdf_text(pdf_file):
    reader = PdfReader(BytesIO(pdf_file.getvalue()))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def create_chunks(pages, chunk_size=1000, overlap=150):
    chunks = []

    for page in pages:
        text = page["text"]

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


# --------------------------------------------------
# TF-IDF RETRIEVAL
# --------------------------------------------------

def search_chunks(question, chunks, top_k=5):

    documents = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:
        document_vectors = vectorizer.fit_transform(documents)

        question_vector = vectorizer.transform([question])

        similarities = cosine_similarity(
            question_vector,
            document_vectors
        ).flatten()

    except ValueError:
        return []

    best_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in best_indices:
        if similarities[index] > 0:
            results.append({
                "text": chunks[index]["text"],
                "page": chunks[index]["page"],
                "score": float(similarities[index])
            })

    return results


# --------------------------------------------------
# ANSWER GENERATION
# --------------------------------------------------

def generate_answer(question, relevant_chunks, model, temperature):

    if not relevant_chunks:
        return (
            "I could not find relevant information in the "
            "uploaded PDF to answer this question."
        )

    context = ""

    for item in relevant_chunks:
        context += (
            f"\n[Page {item['page']}]\n"
            f"{item['text']}\n"
        )

    prompt = f"""
You are a PDF question-answering assistant.

Answer the user's question using ONLY the information
provided in the PDF context below.

Instructions:
1. Do not use outside knowledge.
2. Do not invent facts or information.
3. If the answer is not available in the provided context,
   clearly state that it could not be found in the PDF.
4. Mention the relevant PDF page numbers in your answer.
5. Give a clear and direct response.

PDF CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions strictly using "
                    "the supplied PDF context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=1200
    )

    return response.choices[0].message.content


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    st.subheader("AI Model")

    try:
        available_models = get_models(api_key)

        if not available_models:
            st.error("No compatible models were returned by Groq.")
            st.stop()

        default_model = (
            "llama-3.3-70b-versatile"
            if "llama-3.3-70b-versatile" in available_models
            else available_models[0]
        )

        selected_model = st.selectbox(
            "Choose a Groq model",
            available_models,
            index=available_models.index(default_model)
        )

        if st.button("🔄 Refresh Models"):
            get_models.clear()
            st.rerun()

    except Exception as e:
        st.error(f"Could not fetch Groq models: {e}")
        st.stop()

    st.subheader("Temperature")

    temperature = st.slider(
        "Response creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1
    )

    st.caption(
        "Lower temperature produces more focused and "
        "factual responses."
    )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.sidebar.header("📄 Upload PDF")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)


# --------------------------------------------------
# PROCESS UPLOADED PDF
# --------------------------------------------------

if uploaded_file is not None:

    file_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get("file_hash") != file_hash:

        with st.spinner("Reading and processing PDF..."):

            try:
                pages = extract_pdf_text(uploaded_file)

                if not pages:
                    st.error(
                        "No extractable text found. "
                        "This PDF may be scanned or image-based."
                    )
                    st.stop()

                chunks = create_chunks(pages)

                st.session_state.pages = pages
                st.session_state.chunks = chunks
                st.session_state.file_hash = file_hash
                st.session_state.messages = []

            except Exception as e:
                st.error(f"PDF processing failed: {e}")
                st.stop()

    st.sidebar.success("PDF processed successfully!")

    st.sidebar.write(
        f"**Pages:** {len(st.session_state.pages)}"
    )

    st.sidebar.write(
        f"**Text chunks:** {len(st.session_state.chunks)}"
    )

    st.success(f"Currently reading: {uploaded_file.name}")

    st.info(
        "Your PDF is ready. Enter a question below to begin."
    )

    # ----------------------------------------------
    # DISPLAY CHAT HISTORY
    # ----------------------------------------------

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("📖 Pages used"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**Page {source['page']}**"
                        )
                        st.write(source["text"])

    # ----------------------------------------------
    # USER QUESTION
    # ----------------------------------------------

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:
                    relevant_chunks = search_chunks(
                        question,
                        st.session_state.chunks,
                        top_k=5
                    )

                    answer = generate_answer(
                        question,
                        relevant_chunks,
                        selected_model,
                        temperature
                    )

                    st.markdown(answer)

                    if relevant_chunks:
                        with st.expander("📖 Pages used"):
                            unique_pages = sorted(
                                set(
                                    item["page"]
                                    for item in relevant_chunks
                                )
                            )

                            st.write(
                                "**Referenced pages:**",
                                ", ".join(map(str, unique_pages))
                            )

                            for source in relevant_chunks:
                                st.markdown(
                                    f"**Page {source['page']}**"
                                )
                                st.write(source["text"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": relevant_chunks
                    })

                except Exception as e:
                    error_message = (
                        f"An error occurred while generating "
                        f"the answer: {e}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })

else:

    st.info(
        "👈 Upload a PDF using the sidebar to start "
        "chatting with your document."
    )

    st.markdown("""
    ### How to use this application

    1. Upload a PDF document.
    2. Select an available Groq AI model.
    3. Adjust the response temperature.
    4. Enter your question in the chat box.
    5. Expand Pages used to verify the source information.
    """)
