"""
Functions to get comments from YouTube videos using the YouTube Data API v3.
"""

import os
import re
import requests
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(ROOT, ".env"))

API_KEY = os.getenv("YOUTUBE_API_KEY")
URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def get_video_id(link):
    """Extracts the video id from a YouTube link."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", link)
    return match.group(1) if match else None


def get_comments(video_id, max_comments=50):
    """Returns a list with the most relevant comments of a video."""
    comments = []
    params = {
        "part": "snippet",
        "videoId": video_id,
        "maxResults": min(max_comments, 100),
        "order": "relevance",
        "textFormat": "plainText",
        "key": API_KEY,
    }

    while len(comments) < max_comments:
        response = requests.get(URL, params=params)
        response.raise_for_status()
        data = response.json()

        for item in data["items"]:
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            text = snippet["textDisplay"].strip()
            if text:
                comments.append({"text": text, "likes": snippet["likeCount"]})

        # Stop if there are no more pages
        if "nextPageToken" not in data:
            break
        params["pageToken"] = data["nextPageToken"]

    return comments[:max_comments]