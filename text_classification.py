import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.linear_model import LogisticRegression

load_dotenv()
client = genai.Client()

def get_embeddings(texts):
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=texts,
        config=types.EmbedContentConfig(task_type="CLASSIFICATION")
    )
    return np.array([e.values for e in response.embeddings])

# 1. Small labeled training dataset
train_texts = [
    "The new GPU accelerates deep learning training by 3x.",
    "Cloud servers automatically scale during high traffic.",
    "The striker scored a winning goal in the final minute.",
    "She broke the world record in the 400-meter sprint.",
    "Simmer the tomatoes with garlic and fresh basil.",
    "Whisk the eggs until stiff peaks form for the meringue."
]
train_labels = ["Tech", "Tech", "Sports", "Sports", "Food", "Food"]

# 2. Convert text to embeddings and train a simple classifier
X_train = get_embeddings(train_texts)
classifier = LogisticRegression()
classifier.fit(X_train, train_labels)

# 3. Predict categories for brand-new sentences
new_texts = [
    "Kubernetes orchestrates Docker containers in production.",
    "Add a pinch of cumin to the roasted vegetables.",
    "The quarterback threw a 50-yard touchdown pass."
]
X_new = get_embeddings(new_texts)
predictions = classifier.predict(X_new)

for text, label in zip(new_texts, predictions):
    print(f"[{label}] -> {text}")