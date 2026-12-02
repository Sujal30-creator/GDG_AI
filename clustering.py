import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.cluster import KMeans

load_dotenv()
client = genai.Client()

# 1. Unlabeled data mixing 3 hidden topics (Space, Finance, Pets)
texts = [
    "NASA launched a new telescope to study exoplanets.",
    "Mars rovers analyze soil samples for signs of ancient water.",
    "Interest rates impact mortgage payments and inflation.",
    "Diversifying your stock portfolio reduces investment risk.",
    "Golden retrievers need daily walks and mental stimulation.",
    "Cats often purr when they feel relaxed and safe."
]

# 2. Generate embeddings optimized for clustering
response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=texts,
    config=types.EmbedContentConfig(task_type="CLUSTERING")
)
vectors = np.array([e.values for e in response.embeddings])

# 3. Group into 3 clusters using K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
cluster_ids = kmeans.fit_predict(vectors)

# 4. Display the discovered groups
clusters = {}
for text, cid in zip(texts, cluster_ids):
    clusters.setdefault(cid, []).append(text)

for cid, items in sorted(clusters.items()):
    print(f"\n--- Cluster {cid} ---")
    for item in items:
        print(f"  * {item}")