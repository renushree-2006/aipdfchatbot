import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.title("📄 Simple PDF Chatbot")

files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if files:
    docs = []

    for f in files:
        with open(f.name, "wb") as w:
            w.write(f.getbuffer())

        docs += PyPDFLoader(f.name).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    ).split_documents(docs)

    db = FAISS.from_documents(
        chunks,
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )

    st.session_state.db = db
    st.success("PDF processed!")

query = st.text_input("Ask question")

if query and "db" in st.session_state:
    docs = st.session_state.db.similarity_search(query, k=3)

    st.write("📄 Answer:")
    st.write("\n\n".join([d.page_content for d in docs]))