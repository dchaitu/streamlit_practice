import os
import chromadb
import uuid

from chromadb import Settings


def create_chromadb():
    # client = chromadb.Client() # for RAM usage
    client = chromadb.PersistentClient(path="./chroma_data", settings=Settings(anonymized_telemetry=False,
                                                                               allow_reset=True)) # for disk usage
    # client = chromadb.HttpClient(host="localhost", port=8000)  chroma run # for HTTP usage
    collection = client.get_or_create_collection(name="resume")
    with open("about_me.txt", "r") as f:
        resume_lines = f.read().splitlines()
    collection.add(ids=[str(uuid.uuid4()) for _ in resume_lines],
                   documents=resume_lines,
                   metadatas=[{"line":line} for line in range(len(resume_lines))])

    return collection


collection = create_chromadb()
print(collection.count())
print("*"*50)
print(collection.peek())
print("*"*50)

def query_data(collection):
    results = collection.query(
    query_texts = ["What is the person college rank?", "What is the person education?"],
        n_results=5
    )
    for i ,query_results in enumerate(results["documents"]):
        print(f"Query {i}")
        print("\n".join(query_results))

print("*"*50)
query_data(collection)
print("*"*50)
