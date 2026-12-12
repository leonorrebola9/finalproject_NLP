"""
Groups comments into topics (clusters) and gives each topic a short name.

1. Each comment is turned into a vector (embedding) with the local model
   nomic-embed-text (Ollama). Similar comments get similar vectors.
2. The vectors are grouped with K-Means (scikit-learn).
3. The vectors are reduced to 2 dimensions with PCA, to draw a map.
4. Mistral reads a few comments of each group and suggests a name for the topic.
"""

import re
import ollama
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

EMBED_MODEL = "nomic-embed-text"
NAME_MODEL = "mistral:7b"

NAME_PROMPT = (
    "These social media comments belong to the same group:\n\n"
    "{comments}\n\n"
    "Give a short name (2 to 4 separate words) for the topic these comments have in common. "
    "Write the name in the same language as the comments. "
    "Answer only with the name: no quotes, no explanations, no translations."
)


def embed(texts):
    """Turn each comment into a vector (nomic-embed-text recommends the prefix 'clustering: ')."""
    response = ollama.embed(model=EMBED_MODEL, input=["clustering: " + t for t in texts])
    return response["embeddings"]


def find_topics(texts, n_topics):
    """Returns the topic of each comment and its 2D position (for the map)."""
    vectors = embed(texts)
    kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors)
    points = PCA(n_components=2, random_state=42).fit_transform(vectors)
    return labels, points


def name_topic(texts, max_examples=8):
    """Ask Mistral for a short name for a group of comments."""
    examples = "\n".join(f"- {t[:200]}" for t in texts[:max_examples])
    response = ollama.chat(
        model=NAME_MODEL,
        messages=[{"role": "user", "content": NAME_PROMPT.format(comments=examples)}],
        options={"temperature": 0},
    )
    name = response["message"]["content"].strip().split("\n")[0]
    name = re.sub(r"\(.*?\)", "", name)              # remove explanations in brackets
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)  # "SocialMediaHumor" -> "Social Media Humor"
    name = name.replace("_", " ")                     # "Politica_Humorosa" -> "Politica Humorosa"
    name = name.strip(' ."*\'“”')
    return " ".join(name.split()[:5]) or "Sem nome"