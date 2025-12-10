# import os
#
# import PyPDF2
# import chromadb
# import streamlit as st
# from dotenv import load_dotenv
# from google.genai import Client
# from streamlit import expander
#
#
# load_dotenv()
# client = Client(api_key=os.getenv("GOOGLE_API_KEY"))
# chat_history = []
# st.title("Chatbot testing")
#
# DATA_PATH = r"data"
# CHROMA_PATH = r"chroma_db"
#
#
# chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
# collection = chroma_client.get_or_create_collection(name="bio_data")
#
# if collection.count() ==0:
#     with st.spinner("Processing document..."):
#         pdf_path = os.path.join(DATA_PATH, "Professional_CV.pdf")
#     # loader = PyPDF2.PdfReader(os.path.join(DATA_PATH,"bio_data.pdf"))
#         if os.path.exists(pdf_path):
#             loader = PyPDF2.PdfReader(pdf_path)
#             all_chunks = []
#             chunk_id = 0
#             for page_id, page in enumerate(loader.pages):
#                 text = page.extract_text()
#                 chunks = [text[i:i+500] for i in range(0,len(text),400)] #overlap 100
#                 for chunk in chunks:
#                     if chunk.strip():
#                         try:
#                             response = client.models.embed_content(
#                                 model="models/embedding-001",
#                                 contents=chunk
#                             )
#                             embedding = response.embeddings[0].values
#
#
#                             collection.add(
#                                 documents=[chunk],
#                                 embeddings=[embedding],
#                                 ids=[f"chunk_{chunk_id}"],
#                                 metadatas=[{
#                                     "page":page_id+1,
#                                     "chunk":chunk_id,
#                                     "source":pdf_path
#                                 }]
#                             )
#                             chunk_id += 1
#                         except Exception as e:
#                             st.error(f"Error processing chunk {e}")
#                             break
#             st.success("Document processed successfully!")
#
#         else:
#             st.error("Document not found!")
# else:
#     st.info(f"Vector db with {collection.count()} chunks")
#
#
# if 'messages' not in st.session_state:
#     st.session_state.messages = []
#
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.write(message["content"])
#
# prompt = st.chat_input("Your message")
# # if prompt:
# #     chat_history.append({"role":"user","content":prompt})
# #     st.chat_message("user").write(prompt)
# #     st.session_state.messages.append({"role":"user","content":prompt})
# #     response = client.models.generate_content(
# #         model="gemini-2.5-flash-lite",
# #         contents=[{"role":"user","parts":[{"text":prompt}]}]
# #     )
# #     st.chat_message("assistant").write(response.candidates[0].content.parts[0].text)
# #     chat_history.append({"role":"assistant","content":response.candidates[0].content.parts[0].text})
# #     st.session_state.messages = chat_history
#
# if prompt:
#     st.session_state.messages.append({"role":"user","content":prompt})
#     with st.chat_message("user"):
#         st.write(prompt)
#
#     with st.chat_message("assistant"):
#         with st.spinner("Thinking..."):
#             query_response = client.models.generate_content(
#                     model="gemini-2.5-flash-lite",
#                     contents=prompt,
#                 )
#             query_embedding = query_response.embeddings[0].values
#
#             results = collection.query(
#                 query_embeddings=[query_embedding],
#                 n_results=3
#             )
#
#             if results["documents"] and results["documents"][0]:
#                 retrieved_chunks = results["documents"][0]
#                 retrieved_metadata = results["metadatas"][0]
#                 context = "\n\n".join(retrieved_chunks)
#
#                 with st.expander("Retrieved Context"):
#                     for i, (chunk, metadata) in enumerate(zip(retrieved_chunks, retrieved_metadata),1):
#                         st.write(f"Chunk {i+1}, Page: {metadata['page']}")
#                         st.write(chunk[:200] + "...")
#
#                 rag_prompt = f"""Based on the following context, answer the question.
#                 Context:
#                 {context}
#                 Question: {prompt}
#                 Answer:"""
#                 response = client.models.generate_content(
#                     model="gemini-2.5-flash-lite",
#                     contents=rag_prompt,
#                 )
#                 st.write(response.candidates[0].content.parts[0].text)
#
#
#
#
#
#
#
import streamlit as st
from google.genai import Client
import chromadb
import PyPDF2
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
client = Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize Streamlit
st.title("RAG Chatbot with ChromaDB")

# Paths
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# Initialize ChromaDB with persistent storage
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="bio_data")

# ====================================
# LOAD DOCUMENT INTO CHROMADB (ONE-TIME SETUP)
# ====================================

embed_model = "models/text-embedding-004"
llm_model = "gemini-2.5-flash"
# Only load if collection is empty (avoid reloading on every run)
if collection.count() == 0:
    with st.spinner("📚 Loading document into vector database..."):
        pdf_path = os.path.join(DATA_PATH, "Professional_CV.pdf")

        if os.path.exists(pdf_path):
            loader = PyPDF2.PdfReader(pdf_path)

            all_chunks = []
            chunk_id = 0

            # Process each page
            for page_num, page in enumerate(loader.pages):
                text = page.extract_text()

                if text.strip():  # Only process non-empty pages
                    # Create chunks (500 characters each)
                    chunks = [text[i:i + 500] for i in range(0, len(text), 400)]  # 100 char overlap

                    for chunk in chunks:
                        if chunk.strip():  # Skip empty chunks
                            try:
                                # Create embedding
                                response = client.models.embed_content(
                                    model=embed_model,
                                    contents=chunk
                                )
                                embedding = response.embeddings[0].values

                                # Add to ChromaDB
                                collection.add(
                                    documents=[chunk],
                                    embeddings=[embedding],
                                    ids=[f"chunk_{chunk_id}"],
                                    metadatas=[{
                                        "page": page_num + 1,
                                        "source": "bio_data.pdf"
                                    }]
                                )
                                chunk_id += 1

                            except Exception as e:
                                st.error(f"Error processing chunk: {e}")

            st.success(f"✅ Document loaded! Created {chunk_id} chunks from {len(loader.pages)} pages.")
        else:
            st.error(f"❌ PDF not found at: {pdf_path}")
else:
    st.info(f"📊 Vector database ready with {collection.count()} chunks")

# ====================================
# CHAT INTERFACE
# ====================================

# Initialize chat history in session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
prompt = st.chat_input("Ask me anything about the document...")

if prompt:
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # ====================================
    # RAG PIPELINE: RETRIEVE + GENERATE
    # ====================================

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge base..."):
            try:
                # Step 1: Create embedding for user's question
                query_response = client.models.embed_content(
                    model=embed_model,
                    contents=prompt
                )
                query_embedding = query_response.embeddings[0].values

                # Step 2: Search ChromaDB for relevant chunks
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=3  # Retrieve top 3 most relevant chunks
                )

                # Step 3: Extract retrieved context
                if results["documents"] and results["documents"][0]:
                    retrieved_chunks = results["documents"][0]
                    retrieved_metadata = results["metadatas"][0]
                    context = "\n\n".join(retrieved_chunks)

                    # Show retrieved context (optional - for debugging)
                    with st.expander("📄 Retrieved Context (click to view)"):
                        for i, (chunk, meta) in enumerate(zip(retrieved_chunks, retrieved_metadata), 1):
                            st.markdown(f"**Chunk {i}** (Page {meta['page']}):")
                            st.text(chunk[:200] + "...")

                    # Step 4: Generate answer using retrieved context
                    rag_prompt = f"""You are a helpful assistant. Answer the user's question based on the following context from the document.

Context from document:
{context}

User's question: {prompt}

Instructions:
- Answer based primarily on the context provided
- If the answer is not in the context, say "I don't have that information in the document"
- Be concise and accurate
- Cite specific details from the context when possible

Answer:"""

                    # Generate response
                    response = client.models.generate_content(
                        model=llm_model,
                        contents=rag_prompt
                    )

                    assistant_message = response.text

                else:
                    # No relevant context found
                    assistant_message = "I couldn't find relevant information in the document to answer your question. Could you rephrase or ask something else?"

            except Exception as e:
                assistant_message = f"❌ Error: {str(e)}"

        # Display assistant response
        st.write(assistant_message)

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": assistant_message})

# ====================================
# SIDEBAR: DATABASE INFO & CONTROLS
# ====================================

with st.sidebar:
    st.header("📊 Database Info")
    st.write(f"**Total chunks:** {collection.count()}")
    st.write(f"**Collection:** {collection.name}")

    st.divider()

    st.header("🛠️ Controls")

    # Clear chat history
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    # Reload document
    if st.button("🔄 Reload Document"):
        # Delete all existing chunks
        try:
            all_items = collection.get()
            if all_items['ids']:
                collection.delete(ids=all_items['ids'])
            st.success("✅ Database cleared. Reload the page to re-index the document.")
        except Exception as e:
            st.error(f"Error clearing database: {e}")

    st.divider()

    st.header("💡 Tips")
    st.markdown("""
    - Ask specific questions about the document
    - You can see what context was retrieved by expanding "Retrieved Context"
    - The chatbot only answers based on the document content
    """)

# ====================================
# FOOTER
# ====================================

st.divider()
st.caption("🤖 RAG Chatbot powered by Google Gemini + ChromaDB")