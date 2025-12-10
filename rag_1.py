import streamlit as st
from google import genai
from dotenv import load_dotenv
import os
import chromadb
import PyPDF2

# You may need to install the following:
# pip install streamlit google-genai python-dotenv chromadb pypdf

load_dotenv()

# --- Configuration and Initialization ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if GOOGLE_API_KEY is None:
    st.error("Please set the GOOGLE_API_KEY environment variable.")
    st.stop()  # Stop execution if API key is missing

genai.configure(api_key=GOOGLE_API_KEY)
# Initialize the model once for use in the RAG section
# FIX: Use the correct, short model name
RAG_MODEL = "gemini-2.5-flash"
MODEL = genai.GenerativeModel(RAG_MODEL)

st.title("Gemini RAG Demo 📚")

# Vector DB setup
chroma = chromadb.Client()
COLLECTION_NAME = "docs"
collection = chroma.get_or_create_collection(COLLECTION_NAME)

# --- File Uploader and Processing Logic (Triggered by Button) ---
upload_file = st.file_uploader("Upload a TXT or PDF file", type=["txt", "pdf"])
chunks = ""

# A container for displaying status messages after processing
status_container = st.empty()

# The button to start the processing
if st.button("Load and Index Document"):
    if upload_file is None:
        status_container.warning("Please upload a file first!")
    else:
        # Use a spinner for a better user experience during indexing
        with st.spinner("Processing and creating embeddings..."):
            upload_file_content = ""

            # Read content based on file type
            if upload_file.type == "text/plain":
                upload_file_content = upload_file.getvalue().decode("utf-8")

            elif upload_file.type == "application/pdf":
                try:
                    pdf_reader = PyPDF2.PdfReader(upload_file)
                    for page in pdf_reader.pages:
                        # Append text, adding a newline for separation
                        upload_file_content += page.extract_text() + "\n"
                except Exception as e:
                    status_container.error(f"Error reading PDF: {e}")
                    st.stop()

            if upload_file_content.strip():
                # Simple fixed-size chunking (can be improved with better methods)
                chunks = [upload_file_content[i:i + 500] for i in range(0, len(upload_file_content), 500)]

                # Clear the existing collection before adding new content
                chroma.delete_collection(COLLECTION_NAME)
                collection = chroma.get_or_create_collection(COLLECTION_NAME)  # Recreate empty collection

                # Add chunks to vector database
                embeddings_list = []
                ids_list = []
                documents_list = []

                try:
                    for i, chunk in enumerate(chunks):
                        # The embedding model is used inside a loop, better to batch this for performance
                        embedding = genai.embed_content(
                            model="models/gemini-embedding-001",
                            content=chunk
                        )["embedding"]

                        embeddings_list.append(embedding)
                        documents_list.append(chunk)
                        ids_list.append(f"{upload_file.name}_{i}")

                    # Batch add for potentially better performance
                    collection.add(
                        documents=documents_list,
                        embeddings=embeddings_list,
                        ids=ids_list
                    )

                    status_container.success(f"✅ Document loaded! Created {len(chunks)} chunks and indexed them.")

                except Exception as e:
                    status_container.error(f"Error during embedding or indexing: {e}")
                    # Remove the file from memory if processing fails
                    upload_file = None

            else:
                status_container.warning("The file appears to be empty or could not be read.")

# --- RAG Query Section ---

st.markdown("---")
st.subheader("Ask a Question")
user_prompt = st.text_input("Enter your question related to the document:")

# The RAG process runs when the user types a prompt
if user_prompt:

    if collection.count() == 0:
        st.warning("Please upload and index a document first!")
    else:
        try:
            # Create embedding for the question (Query)
            # FIX: Ensure the same embedding model is used for query as for indexing!
            q_embed = genai.embed_content(
                model="models/gemini-embedding-001",
                content=user_prompt
            )["embedding"]

            # Search vector database for relevant chunks (Retrieval)
            results = collection.query(
                query_embeddings=[q_embed],
                n_results=3  # Get the top 3 relevant chunks
            )

            # Combine retrieved chunks
            retrieved_text = "\n\n".join(results["documents"][0])

            # Show what was retrieved (optional - for debugging)
            with st.expander("Retrieved Context (for RAG)"):
                st.markdown(f"**Context Chunks:**\n\n{retrieved_text}")

            # Generate answer using Gemini (Generation)
            response = MODEL.generate_content(
                f"""You are an expert Q&A system. Based ONLY on the following context, answer the question.
                Context:
                {retrieved_text}
                Question: {user_prompt}
                Answer:"""
            )

            # Display answer
            st.write("### 🤖 Answer:")
            st.info(response.text)

        except Exception as e:
            st.error(f"❌ An error occurred during RAG process: {e}")