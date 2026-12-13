'''
collect_sample.py

Creates a sample of YouTube comments to be ANNOTATED BY HAND, to measure how well
the model works on YouTube (the platform used by the app).

1. Gets the most relevant comments of a few English videos of different topics.
2. Removes repeated and very long comments (to keep the annotation quick).
3. Shuffles them (fixed seed) and saves data/youtube/youtube_sample.csv with an
   EMPTY "label" column, to be filled in by hand. The model's answers are NOT shown,
   so the annotation is not influenced by them.

Labels to write in the "label" column (same definitions as in the report):
    positive, negative, ambiguous, neutral
    mixed  -> comments with clearly different sentiments (left out, as in GoEmotions)

Run from the project root:  python src/youtube/collect_sample.py
'''

import os
import pandas as pd
from youtube_api import get_video_id, get_comments

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT = os.path.join(ROOT, "data", "youtube", "youtube_sample.csv")

# English videos of different topics (change the links if you want)
VIDEOS = {
    "f1": "https://www.youtube.com/watch?v=wE0eOWTJi3E",
    "video_2": "https://www.youtube.com/watch?v=iRYZjOuUnlU",
    "video_3": "https://www.youtube.com/watch?v=l-l9PH1KHfk&t=1s",
}
PER_VIDEO = 50     # comments collected per video (some will be removed or left out as mixed)
MAX_LENGTH = 300   # longer comments are removed, to keep the annotation quick

# Never overwrite a file that may already have annotations
if os.path.exists(OUTPUT):
    raise SystemExit(f"{OUTPUT} already exists. Delete it first if you really want a new sample.")

rows = []
for name, link in VIDEOS.items():
    comments = get_comments(get_video_id(link), max_comments=PER_VIDEO)
    rows += [{"video": name, "text": c["text"]} for c in comments]
    print(f"{name}: {len(comments)} comments")

df = pd.DataFrame(rows)
df = df[df["text"].str.len() <= MAX_LENGTH].drop_duplicates("text")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle, so the videos are mixed
df.insert(0, "id", range(1, len(df) + 1))
df["label"] = ""  # to be filled in by hand

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")  # utf-8-sig: opens correctly in Excel
print(f"\nSaved {len(df)} comments to data/youtube/youtube_sample.csv")
print("Fill in the 'label' column with: positive, negative, ambiguous, neutral (or mixed).")