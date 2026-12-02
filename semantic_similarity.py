import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv() #initializes the central client object in the Google Gen-AI Python SDK
client = genai.Client()

# 1. Your mini "knowledge base"
documents = [
    "Python is widely used for machine learning and data science.",
    "You can bake sourdough bread using flour, water, salt, and wild yeast.",
    "Neural networks learn patterns by adjusting weights during training.",
    "Regular cardio exercise strengthens the heart and improves stamina."
]

# 2. Embed the documents
doc_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=documents,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
)
doc_vectors = np.array([e.values for e in doc_response.embeddings])

# 3. Embed the user's search query (notice: no exact keyword overlap!)
query = "How do AI models learn from data?"
query_response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=query,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
)
query_vector = np.array([query_response.embeddings[0].values])

# 4. Calculate Cosine Similarity and rank results
scores = cosine_similarity(query_vector, doc_vectors)[0]
ranked_indices = np.argsort(scores)[::-1]

print(f"Query: '{query}'\n")
for idx in ranked_indices:
    print(f"Score: {scores[idx]:.4f} | {documents[idx]}")