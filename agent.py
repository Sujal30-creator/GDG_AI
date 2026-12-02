import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

result = client.models.embed_content(
        model="gemini-embedding-2",
        contents="What is the meaning of life?"
)
print(result.embeddings)

# vector = result.embeddings[0].values
# print(f"Vector dimensions: {len(vector)}")
# print(f"First 5 coordinates: {vector[:5]}")