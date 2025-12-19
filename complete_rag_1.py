import os
import uuid
import json
import chromadb
from PyPDF2 import PdfReader
import google.genai as genai
from chromadb import EmbeddingFunction
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from google.genai.types import GenerateContentConfig, Part
import streamlit as st


load_dotenv()

if "all_collections" not in st.session_state:
    st.session_state.all_collections = {}

if "client" not in st.session_state:
    st.session_state.client = None

def chunk_text(text, chunk_size=350, overlap=75):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += chunk_size - overlap  # move with overlap

    return chunks


def get_chromadb_collection(embedding_function: EmbeddingFunction, collection_name:str, chroma_path:str, pdf_path:str, chunk_size=350, overlap=75):
    """
    Creates and returns a ChromaDB collection, ensuring it's cleared and
    re-populated with the correct embedding function.
    """
    client = chromadb.PersistentClient(path=chroma_path)
    list_collections = client.list_collections()
    print("List of Collections:", list_collections)
    try:
        collection = client.get_collection(collection_name, embedding_function=embedding_function)

        print("Using existing ChromaDB collection.")
        return collection
    except Exception:
        print("Collection not found. Creating new one...")
    print("Creating new ChromaDB collection...")
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
    )

    reader = PdfReader(file_path)
    pages = reader.pages
    print("pages ",pages)
    texts = [page.extract_text() for page in pages]
    full_text = "\n".join(texts)
    chunks = chunk_text(full_text, chunk_size, overlap)
    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=chunks,
        metadatas=[{"line": line} for line in range(len(chunks))]
    )

    return collection


def rag_retrieve(collection, query, k=5):
    """
    Retrieves relevant documents from ChromaDB using the collection's
    configured embedding function.
    """
    # No need to manually embed the query. ChromaDB will use the TitanEmbeddingFunction.
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_docs = results["documents"][0]
    print("Retrieved docs: ", retrieved_docs)
    return "\n".join(retrieved_docs)


def rag_generate(prompt, context):
    """
    Generates a response using a generative model based on the prompt and context.
    """
    # Ensure the GOOGLE_API_KEY is set in your environment
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set.")

    # genai.configure(api_key=api_key)
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        config=GenerateContentConfig(
            system_instruction=[
                "You are an company recruiter. Always answer in simple language, "
                "avoid technical jargon, and keep responses short."
            ],
        ),
        contents=[
            {"role": "user",
             "parts": [
                 {"text": f"Users Question: {prompt}"},
                 {"text": f"Reference document: {context}"}
             ]}
        ]

    )

    return response.text


def final_response(prompt, collection, top_k=5):
    """
    Orchestrates the RAG pipeline: retrieve context and generate an answer.
    """
    context = rag_retrieve(collection, prompt,top_k)
    answer = rag_generate(prompt, context)
    return answer


def save_responses(file_path, query, response):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            try:
                responses = json.load(f)
            except:
                responses = []
    else:
        responses = []
    responses.append({
        "query": query,
        "response": response
    })

    with open(file_path, "w") as f:
        json.dump(responses, f, indent=4)


if __name__ == "__main__":
    # Initialize the custom embedding function
    embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    st.title("Using RAG with SentenceTransformerEmbeddingFunction")
    # uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    # collection_name = st.text_input("Collection name", "updated_resume")
    # user_query = st.text_input("Ask a question")

    chroma_path = "./chroma_data_final"
    file_path = "./data/Professional_CV.pdf"

    with st.sidebar:
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        collection_name = st.text_input("Collection name", "resume_collection")
        process_btn = st.button("Process Document")

    if process_btn and uploaded_file:
        with st.spinner("Analyzing PDF..."):
            os.makedirs("./tmp", exist_ok=True)
            pdf_path = f"./tmp/{uploaded_file.name}"
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.read())

            # Save collection to session state
            st.session_state.collection = get_chromadb_collection(
                embedding_function=embedding_function,
                collection_name=collection_name,
                chroma_path=chroma_path,
                pdf_path=pdf_path,
            )
            st.success("PDF Processed and Vectorized!")

    # --- CHAT INTERFACE ---
    user_query = st.text_input("Ask a question about the document:")

    if user_query:
        if st.session_state.collection is not None:
            with st.spinner("Searching..."):
                context = rag_retrieve(st.session_state.collection, user_query)
                answer = rag_generate(user_query, context)
                st.subheader("Recruiter's Answer:")
                st.write(answer)
        else:
            st.warning("Please upload and process a PDF first.")