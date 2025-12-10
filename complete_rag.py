import os

from dotenv import load_dotenv
from google.genai.types import GenerateContentConfig

# Unset the problematic environment variable if it exists
if "CHROMA_API_IMPL" in os.environ:
    del os.environ["CHROMA_API_IMPL"]

import uuid
import boto3
import json
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
import google.genai as genai

load_dotenv()

# Define a custom embedding function for Amazon Titan
class TitanEmbeddingFunction(EmbeddingFunction):
    def __init__(self, region_name="us-east-1", model_id="amazon.titan-embed-text-v1"):
        self.client = boto3.client("bedrock-runtime", region_name=region_name)
        self.model_id = model_id

    def __call__(self, input: Documents) -> Embeddings:
        """
        Embeds a list of documents using the Amazon Titan model.
        """
        embeddings = []
        for doc in input:
            body = json.dumps({"inputText": doc})
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=body,
                contentType='application/json',
                accept='application/json'
            )
            response_body = json.loads(response['body'].read())
            embeddings.append(response_body['embedding'])
        return embeddings

def create_chromadb(embedding_function: EmbeddingFunction):
    """
    Creates and returns a ChromaDB collection, ensuring it's cleared and
    re-populated with the correct embedding function.
    """
    client = chromadb.PersistentClient(
        path="./chroma_data_final",
    )

    # # Reset the database to ensure we're using the new embedding function
    # # client.reset()
    # client = chromadb.Client()

    # collection = client.get_or_create_collection(
    #     name="resume",
    #     embedding_function=embedding_function  # Use the provided embedding function
    # )
    try:
        collection = client.get_collection("resume")

        print("Using existing ChromaDB collection.")
        return collection
    except Exception:
        print("Collection not found. Creating new one...")
    collection = client.create_collection(
        name="resume",
        embedding_function=embedding_function,
    )

    with open("about_me.txt", "r") as f:
        resume_lines = f.read().splitlines()

    collection.add(
        ids=[str(uuid.uuid4()) for _ in resume_lines],
        documents=resume_lines,
        metadatas=[{"line": line} for line in range(len(resume_lines))]
    )

    return collection

def rag_retrieve(collection, query, k=3):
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
            "You are an expert assistant. Always answer in simple language, "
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

def final_response(prompt):
    """
    Orchestrates the RAG pipeline: retrieve context and generate an answer.
    """
    context = rag_retrieve(collection, prompt)
    answer = rag_generate(prompt, context)
    return answer

# --- Main Execution ---
if __name__ == "__main__":
    # 1. Initialize the custom embedding function
    titan_ef = TitanEmbeddingFunction()

    # 2. Create the ChromaDB collection with the correct embedding function
    collection = create_chromadb(embedding_function=titan_ef)
    print(f"Collection '{collection.name}' created with {collection.count()} items.")
    print("*"*50)

    # 3. Define a query and get the final response from the RAG pipeline
    user_query = "What is the person's name and their highest level of education and his marks or grades?"
    user_query1 = "What kind of jobs he is suitable for?"
    print(f"User Query: {user_query1}\n")
    
    answer = final_response(user_query1)
    
    print("\nFinal Answer from RAG:")
    print(answer)
    print("*"*50)