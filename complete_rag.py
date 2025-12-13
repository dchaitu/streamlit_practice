import os
import uuid
import boto3
import json
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
import google.genai as genai
from dotenv import load_dotenv
from google.genai.types import GenerateContentConfig


load_dotenv()

# Define a custom embedding function embedded with Amazon Titan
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

# or we can use
# embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def get_chromadb_collection(embedding_function: EmbeddingFunction, collection_name="resume"):
    """
    Creates and returns a ChromaDB collection, ensuring it's cleared and
    re-populated with the correct embedding function.
    """
    client = chromadb.PersistentClient(
        path="./chroma_data_final",
    )
    list_collections = client.list_collections()
    print("List of Collections:", list_collections)
    try:
        collection = client.get_collection(collection_name,embedding_function=embedding_function)

        print("Using existing ChromaDB collection.")
        return collection
    except Exception:
        print("Collection not found. Creating new one...")
    print("Creating new ChromaDB collection...")
    collection = client.create_collection(
        name=collection_name,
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

def final_response(prompt):
    """
    Orchestrates the RAG pipeline: retrieve context and generate an answer.
    """
    context = rag_retrieve(collection, prompt)
    answer = rag_generate(prompt, context)
    return answer

def save_responses(file_path, query, answer):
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
        "answer": query
    })

    with open(file_path, "w") as f:
        json.dump(responses, f, indent=4)

# --- Main Execution ---
if __name__ == "__main__":
    # 1. Initialize the custom embedding function
    titan_embedd = TitanEmbeddingFunction()
    collection_name = "resume"

    # 2. Create the ChromaDB collection with the correct embedding function
    collection = get_chromadb_collection(embedding_function=titan_embedd,collection_name=collection_name)
    print(f"Collection '{collection.name}' created with {collection.count()} items.")
    print("*"*50)

    # 3. Define a query and get the final response from the RAG pipeline
    user_query = input("Enter your query: ")
    print(f"User Query: {user_query}\n")
    
    answer = final_response(user_query)
    responses = []
    # with open("response.json", "w") as f:
    #     user_dict = {user_query: answer}
    #     responses.append(user_dict)
    #     json.dump(responses, f)
    save_responses("response.json", user_query, answer)
    
    print("\nFinal Answer from RAG:")
    print(answer)
    print("*"*50)