"""
Groups comments into topics (clusters) and gives each topic a short name.

1. Each comment is turned into a vector (embedding) with the local model
   bge-m3 (Ollama), which works with many languages. Similar comments get similar vectors.
2. The vectors are grouped with K-Means (scikit-learn), and the silhouette score
   measures how well separated the groups are (from -1 to 1, higher is better).
3. The vectors are reduced to 2 dimensions with PCA, to draw a map.
4. Mistral reads a few comments of each group (and of the other groups, for contrast)
   and suggests a name for what makes the group different.
"""

import re
import ollama
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

EMBED_MODEL = "bge-m3"
NAME_MODEL = "mistral:7b"

NAME_PROMPT = (
    "Comments to name:\n{comments}\n\n"
    "Other comments from the same video:\n{others}\n\n"
    "All the comments are about the same video, so do not use the general subject of the video in the name. "
    "Give a short name (2 to 4 separate words) for what makes the comments to name different from the others. "
    "Write the name in the same language as the comments. "
    "Answer only with the name: no quotes, no explanations, no translations."
)


def embed(texts):
    """Turn each comment into a vector."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


def find_topics(texts, n_topics):
    """Returns the topic of each comment, its 2D position (for the map) and the silhouette score."""
    vectors = embed(texts)
    kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors)
    points = PCA(n_components=2, random_state=42).fit_transform(vectors)
    silhouette = silhouette_score(vectors, labels, metric="cosine")
    return labels, points, silhouette


def name_topic(texts, other_texts, max_examples=8):
    """Ask Mistral for a short name for a group of comments, comparing it with the other groups."""
    examples = "\n".join(f"- {t[:200]}" for t in texts[:max_examples])
    others = "\n".join(f"- {t[:200]}" for t in other_texts[:max_examples])
    response = ollama.chat(
        model=NAME_MODEL,
        messages=[{"role": "user", "content": NAME_PROMPT.format(comments=examples, others=others)}],
        options={"temperature": 0},
    )
    name = response["message"]["content"].strip().split("\n")[0]
    name = re.sub(r"\(.*?\)", "", name)              # remove explanations in brackets
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)  # "SocialMediaHumor" -> "Social Media Humor"
    name = name.replace("_", " ")                     # "Politica_Humorosa" -> "Politica Humorosa"
    name = re.sub(r"\bgroup( [a-z])?\b", "", name, flags=re.IGNORECASE)
    name = name.strip(' ."*\'“”')
    return " ".join(name.split()[:5]).strip(" ,;:-") or "Sem nome"