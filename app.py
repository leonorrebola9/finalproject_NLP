'''
app.py

Sentiment marker for Reddit comments.
Paste one or more comments (one per line), choose the LLM and each comment
is shown with the color of its sentiment:
    red = negative, green = positive, yellow = ambiguous, gray = neutral

Uses the best prompt from the evaluation (few-shot).

Run with:  streamlit run src/app.py
'''

import html
import time
import ollama
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # Gemini key from the .env file

MODELS = {
    "Gemini 3.5 flash-lite (online)": "gemini-3.5-flash-lite",
    "Llama 3.1 8B (local, Ollama)": "llama3.1:8b",
}

# Background color, border color and label of each sentiment
COLORS = {
    "negative":  ("#FDE2E1", "#D93025", "🔴 Negative"),
    "positive":  ("#E3F4E6", "#1E8E3E", "🟢 Positive"),
    "ambiguous": ("#FEF7E0", "#F9AB00", "🟡 Ambiguous"),
    "neutral":   ("#F1F3F4", "#9AA0A6", "⚪ Neutral"),
    "unknown":   ("#FFFFFF", "#DADCE0", "❔ Unknown"),
}

EXAMPLES = """This is the best thing I've seen all week, thank you!
What a waste of time, the devs clearly don't care about us.
Wait, does anyone know when the update comes out?
I bought it yesterday at the store downtown.
Wow, I never realized it was the same actor."""

# If the model answers with an emotion name instead of a sentiment (e.g. "amusement"),
# convert it with the official GoEmotions mapping
EMOTION_TO_SENTIMENT = {
    **dict.fromkeys(["admiration", "amusement", "approval", "caring", "desire", "excitement",
                     "gratitude", "joy", "love", "optimism", "pride", "relief"], "positive"),
    **dict.fromkeys(["anger", "annoyance", "disappointment", "disapproval", "disgust",
                     "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness"], "negative"),
    **dict.fromkeys(["confusion", "curiosity", "realization", "surprise"], "ambiguous"),
}

# Best prompt from the evaluation: few-shot (definitions + 2 examples per sentiment)
PROMPT = (
    "Classify the sentiment of this Reddit comment into one of four labels:\n"
    "- positive: admiration, amusement, approval, caring, desire, excitement, "
    "gratitude, joy, love, optimism, pride or relief\n"
    "- negative: anger, annoyance, disappointment, disapproval, disgust, "
    "embarrassment, fear, grief, nervousness, remorse or sadness\n"
    "- ambiguous: confusion, curiosity, realization or surprise "
    "(e.g. questions, wondering, discovering something, being surprised)\n"
    "- neutral: no clear emotion\n\n"
    "Examples:\n"
    "Comment: I stand fully corrected, thank you!\n"
    "Sentiment: positive\n\n"
    "Comment: I went to the exhibit in Chicago some years ago. It's absolutely stunning\n"
    "Sentiment: positive\n\n"
    "Comment: What a dumbass question to start with...\n"
    "Sentiment: negative\n\n"
    "Comment: I stopped worrying about showing vulnerability years ago but there's still nobody there.\n"
    "Sentiment: negative\n\n"
    "Comment: Am I the only one who can't get the sound to work?\n"
    "Sentiment: ambiguous\n\n"
    "Comment: I was flabbergasted when I saw it.\n"
    "Sentiment: ambiguous\n\n"
    "Comment: Also drill man exists for an alternate for Balrog.\n"
    "Sentiment: neutral\n\n"
    "Comment: That's typical Wigs. Hot one game, cold the next three.\n"
    "Sentiment: neutral\n\n"
    "Answer with one word only: positive, negative, ambiguous or neutral.\n\n"
    "Comment: {comment}\n"
    "Sentiment:"
)


def clean(answer):
    """Keep only the first word of the answer: 'Negative.' -> 'negative'."""
    words = answer.strip().lower().split()
    label = words[0].strip(".*,:!") if words else ""
    label = EMOTION_TO_SENTIMENT.get(label, label)  # "amusement" -> "positive"
    return label if label in COLORS else "unknown"


def classify(comment, model):
    prompt = PROMPT.format(comment=comment)
    if model.startswith("gemini"):
        client = genai.Client()  # finds GEMINI_API_KEY automatically
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        return clean(response.text)
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return clean(response["message"]["content"])


def colored_box(comment, sentiment):
    background, border, label = COLORS[sentiment]
    return (
        f'<div style="background:{background}; border-left:6px solid {border}; '
        f'padding:10px 14px; margin:8px 0; border-radius:6px; color:#202124;">'
        f'<b>{label}</b><br>{html.escape(comment)}</div>'
    )


# ---------- Interface ----------
st.set_page_config(page_title="Reddit Sentiment Marker", page_icon="🎨")
st.title("🎨 Reddit Sentiment Marker")
st.write("Paste Reddit comments (**one per line**) and each one is colored by its sentiment.")
st.markdown("🔴 negative &nbsp; 🟢 positive &nbsp; 🟡 ambiguous &nbsp; ⚪ neutral")

model_name = st.selectbox("LLM", list(MODELS))

if "text" not in st.session_state:
    st.session_state.text = ""
if st.button("Load examples"):
    st.session_state.text = EXAMPLES
text = st.text_area("Comments", key="text", height=180)

if st.button("Classify", type="primary"):
    comments = [line.strip() for line in text.splitlines() if line.strip()]
    if not comments:
        st.warning("Write at least one comment.")
    else:
        results = []
        progress = st.progress(0, text="Classifying...")
        for i, comment in enumerate(comments, start=1):
            try:
                sentiment = classify(comment, MODELS[model_name])
            except Exception as e:
                st.error(f"The model could not answer: {str(e)[:150]}")
                break
            results.append((comment, sentiment))
            # Gemini free tier: max 15 requests per minute -> slow down for long lists
            if MODELS[model_name].startswith("gemini") and len(comments) > 15:
                time.sleep(4.5)
            progress.progress(i / len(comments), text=f"Classifying... {i}/{len(comments)}")
        progress.empty()

        if results:
            # Summary: how many comments of each sentiment
            counts = {s: sum(1 for _, r in results if r == s) for s in COLORS}
            columns = st.columns(4)
            for column, s in zip(columns, ["negative", "positive", "ambiguous", "neutral"]):
                column.metric(COLORS[s][2], counts[s])

            st.markdown("".join(colored_box(c, s) for c, s in results), unsafe_allow_html=True)
            st.caption(f"Model: {model_name} · prompt: few-shot")