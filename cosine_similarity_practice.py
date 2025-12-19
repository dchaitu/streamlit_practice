from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")
sentences = ["This is sentence 1", "Each sentence is converted"]

embeddings = model.encode(sentences)
# print(embeddings)
similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
print(similarity)