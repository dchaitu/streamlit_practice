import streamlit as st
import chromadb
import PyPDF2
import os
import boto3
import json
from google import generativeai as genai

# Configure AWS Bedrock
bedrock_runtime = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.getenv('AWS_REGION', 'us-east-1'),  # Change to your region
)

# Configure Gemini for text generation only
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

st.title("Gemini RAG Demo with Bedrock Embeddings")


# Helper function to get embeddings from Bedrock
def get_bedrock_embedding(text):
    """
    Get embeddings using AWS Bedrock Titan Embeddings model
    """
    model_id = "amazon.titan-embed-text-v1"  # or "amazon.titan-embed-text-v2:0"

    body = json.dumps({
        "inputText": text
    })

    response = bedrock_runtime.invoke_model(
        modelId=model_id,
        body=body,
        contentType='application/json',
        accept='application/json'
    )

    response_body = json.loads(response['body'].read())
    return response_body['embedding']


# Alternative: Cohere embeddings on Bedrock
def get_cohere_embedding(text):
    """
    Get embeddings using Cohere Embed model on Bedrock
    """
    model_id = "cohere.embed-english-v3"

    body = json.dumps({
        "texts": [text],
        "input_type": "search_document"  # or "search_query" for queries
    })

    response = bedrock_runtime.invoke_model(
        modelId=model_id,
        body=body,
        contentType='application/json',
        accept='application/json'
    )

    response_body = json.loads(response['body'].read())
    return response_body['embeddings'][0]


# Vector DB
chroma = chromadb.Client()
collection = chroma.get_or_create_collection("docs")

# Upload file
upload_file = st.file_uploader("Upload a file", type=["txt", "pdf", "docx"])
chunks = ""

if upload_file is not None:
    upload_file_content = ""
    if upload_file.type == "text/plain":
        upload_file_content = upload_file.getvalue().decode("utf-8")

    elif upload_file.type == "application/pdf":
        pdf_reader = PyPDF2.PdfReader(upload_file)
        for page in pdf_reader.pages:
            upload_file_content += page.extract_text()

    if upload_file_content.strip():
        chunks = [upload_file_content[i:i + 500] for i in range(0, len(upload_file_content), 500)]
        try:
            collection.delete(ids=[str(i) for i in range(len(chunks))])
        except:
            pass

        # Add chunks to vector database using Bedrock embeddings
        for i, chunk in enumerate(chunks):
            try:
                # Use Bedrock instead of Gemini for embeddings
                embedding = get_bedrock_embedding(chunk)
                # Alternative: embedding = get_cohere_embedding(chunk)

                collection.add(
                    documents=[chunk],
                    embeddings=[embedding],
                    ids=[f"{upload_file.name}_{i}"]
                )
            except Exception as e:
                st.error(f"Error processing chunk {i}: {e}")
                break

        st.success(f"Document loaded! Created {len(chunks)} chunks.")
    else:
        st.warning("The file appears to be empty.")

# User prompt
user_prompt = st.text_input("Your Prompt")
if user_prompt:
    if collection.count() == 0:
        st.warning("Please upload a document first!")
    else:
        try:
            # Create embedding for the question using Bedrock
            q_embed = get_bedrock_embedding(user_prompt)
            # Alternative: q_embed = get_cohere_embedding(user_prompt)

            # Search vector database for relevant chunks
            results = collection.query(
                query_embeddings=[q_embed],
                n_results=3
            )

            # Combine retrieved chunks
            retrieved_text = "\n\n".join(results["documents"][0])

            # Show what was retrieved
            with st.expander("Retrieved Context"):
                st.write(retrieved_text)

            # Generate answer using Gemini
            model = genai.GenerativeModel("gemini-2.5-flash-live")
            response = model.generate_content(
                f"""Based on the following context, answer the question.
                Context:
                {retrieved_text}
                Question: {user_prompt}
                Answer:"""
            )

            # Display answer
            st.write("### Answer:")
            st.write(response.text)

        except Exception as e:
            st.error(f"❌ Error: {e}")