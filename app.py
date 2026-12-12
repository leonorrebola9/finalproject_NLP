'''
app.py

Sentiment marker for social media comments (interface in Portuguese).
Three modes:
    - one comment per line, written by the user
    - running text, split into sentences
    - comments of a YouTube video, collected with the YouTube Data API v3
Each comment is shown with the color of its sentiment:
    red = negative, green = positive, yellow = ambiguous, gray = neutral
The prompt stays in English (it is the one evaluated on GoEmotions).

Uses the best model (Mistral 7B) and the best prompt (few-shot) from the evaluation.

Run with:  python -m streamlit run app.py
'''

import html
import os
import re
import sys
import ollama
import streamlit as st

# Functions to get comments from YouTube (src/youtube/youtube_api.py)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "src", "youtube"))
from youtube_api import get_video_id, get_comments

# Best model in the evaluation
MODEL_NAME = "Mistral 7B (Mistral AI)"
MODEL = "mistral:7b"

# Modes of the app
MODE_LINES = "Um comentário por linha"
MODE_TEXT = "Texto corrido (dividir em frases)"
MODE_YOUTUBE = "Vídeo do YouTube"

# Background color, accent color and label of each sentiment
COLORS = {
    "negative":  ("#FDECEC", "#D64545", "Negativo"),
    "positive":  ("#E8F6EE", "#2E9E5B", "Positivo"),
    "ambiguous": ("#FFF6E0", "#E0A100", "Ambíguo"),
    "neutral":   ("#F1F0F6", "#8E8AA8", "Neutro"),
    "unknown":   ("#FFFFFF", "#C9C6DA", "Desconhecido"),
}

EXAMPLES = """This is the best thing I've seen all week, thank you!
What a waste of time, the devs clearly don't care about us.
Wait, does anyone know when the update comes out?
I bought it yesterday at the store downtown.
Wow, I never realized it was the same actor."""

EXAMPLE_TEXT = ("I finally finished the game last night. The story was absolutely beautiful and "
                "the music gave me chills! But the last boss was a nightmare, I died like 40 times. "
                "Does anyone know if there will be a sequel?")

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


def split_sentences(text):
    """Split a text into sentences: after . ! ? or … followed by a space, and at line breaks."""
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def classify(comment):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(comment=comment)}],
        options={"temperature": 0},  # same answer every time
    )
    return clean(response["message"]["content"])


def colored_box(comment, sentiment, likes=None):
    background, accent, label = COLORS[sentiment]
    extra = f'<span class="likes">👍 {likes}</span>' if likes is not None else ""
    return (
        f'<div class="card" style="background:{background}; border-left:5px solid {accent};">'
        f'<span class="tag" style="background:{accent};">{label}</span>{extra}'
        f'<div class="comment">{html.escape(comment)}</div></div>'
    )


def highlighted_text(results):
    """The whole text, with each sentence highlighted in the color of its sentiment."""
    spans = ""
    for sentence, sentiment in results:
        background, accent, label = COLORS[sentiment]
        spans += (f'<span class="hl" style="background:{background}; border-bottom:3px solid {accent};" '
                  f'title="{label}">{html.escape(sentence)}</span> ')
    return f'<div class="paragraph">{spans}</div>'


def summary(results):
    """Small cards with how many comments of each sentiment."""
    cards = ""
    for s in ["negative", "positive", "ambiguous", "neutral"]:
        _, accent, label = COLORS[s]
        count = sum(1 for _, r in results if r == s)
        cards += (f'<div class="stat"><div class="dot" style="background:{accent};"></div>'
                  f'<div><div class="stat-value">{count}</div><div class="stat-label">{label}</div></div></div>')
    return f'<div class="stats">{cards}</div>'


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
h1 {color: #5B2A86 !important;}
.subtitle {color: #4A3A5C; font-size: 1.05rem; margin: -6px 0 6px 0;}
.legend {display: flex; gap: 18px; flex-wrap: wrap;}
.legend span {display: inline-flex; align-items: center; gap: 6px; font-size: 0.92rem; color: #4A3A5C;}
.legend i {width: 11px; height: 11px; border-radius: 50%; display: inline-block;}
.panel-title {font-size: 1.1rem; font-weight: 600; color: #5B2A86; margin-bottom: 8px;}
.card {padding: 12px 16px; margin: 10px 0; border-radius: 10px;
       box-shadow: 0 1px 3px rgba(91, 42, 134, 0.10);}
.tag {color: white; font-size: 0.75rem; font-weight: 600; padding: 2px 10px;
      border-radius: 999px; letter-spacing: 0.3px;}
.paragraph {background: white; border-radius: 12px; padding: 18px 20px; line-height: 2.1;
            font-size: 1.05rem; color: #2D1B3D; box-shadow: 0 1px 3px rgba(91, 42, 134, 0.10); margin-bottom: 6px;}
.hl {padding: 3px 4px; border-radius: 4px;}
.likes {float: right; font-size: 0.82rem; color: #4A3A5C;}
.comment {margin-top: 8px; color: #2D1B3D; font-size: 0.98rem;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 8px;}
.stat {background: white; border-radius: 12px; padding: 12px 14px; display: flex; gap: 12px;
       align-items: center; box-shadow: 0 1px 3px rgba(91, 42, 134, 0.10);}
.dot {width: 12px; height: 12px; border-radius: 50%;}
.stat-value {font-size: 1.5rem; font-weight: 700; color: #2D1B3D; line-height: 1;}
.stat-label {font-size: 0.85rem; color: #6B5A7A;}
.empty {background: white; border: 2px dashed #DCC6EA; border-radius: 12px; padding: 40px;
        text-align: center; color: #6B5A7A;}
</style>
"""


# ---------- Interface ----------
st.set_page_config(page_title="Marcador de Sentimentos", page_icon="🔖", layout="wide")


def load_examples():
    st.session_state.text = EXAMPLE_TEXT if st.session_state.get("mode") == MODE_TEXT else EXAMPLES


def clear():
    st.session_state.text = ""


st.markdown(CSS, unsafe_allow_html=True)
st.title("Marcador de Sentimentos para Comentários de Redes Sociais")
legend = "".join(f'<span><i style="background:{COLORS[s][1]};"></i>{COLORS[s][2]}</span>'
                 for s in ["negative", "positive", "ambiguous", "neutral"])
st.markdown(
    f'<p class="subtitle">Cada comentário é avaliado por um modelo de linguagem (LLM) '
    f'e marcado com a cor do seu sentimento</p>'
    f'<div class="legend">{legend}</div>',
    unsafe_allow_html=True,
)
st.divider()

left, right = st.columns([2, 3], gap="large")

with left:
    st.markdown(f"**Modelo:** {MODEL_NAME}, executado localmente com o Ollama")
    mode = st.radio("Modo", [MODE_LINES, MODE_TEXT, MODE_YOUTUBE], key="mode", horizontal=True)

    if mode == MODE_YOUTUBE:
        link = st.text_input(
            "Cola aqui o link de um vídeo do YouTube:",
            placeholder="Ex.: https://www.youtube.com/watch?v=wE0eOWTJi3E",
        )
        n_comments = st.slider("Número de comentários a analisar:", 10, 100, 30, step=10)
        st.caption("São recolhidos os comentários mais relevantes do vídeo. "
                   "Quantos mais comentários, mais demora a classificação.")
        classify_clicked = st.button("Classificar", type="primary", use_container_width=True)
    else:
        text = st.text_area(
            "Escreve aqui os teus comentários (um por linha):" if mode == MODE_LINES
            else "Escreve ou cola aqui um texto (será dividido em frases):",
            key="text",
            height=260,
            placeholder="Ex.: This update is amazing, great job!\nEx.: Why does this keep crashing?",
        )
        b1, b2, b3 = st.columns(3)
        b1.button("Exemplos", on_click=load_examples, use_container_width=True)
        b2.button("Limpar", on_click=clear, use_container_width=True)
        classify_clicked = b3.button("Classificar", type="primary", use_container_width=True)

    st.caption("A avaliação do modelo foi feita com comentários em inglês (GoEmotions).")

with right:
    st.markdown('<div class="panel-title">Resultado</div>', unsafe_allow_html=True)
    if not classify_clicked:
        st.markdown('<div class="empty">Os comentários classificados aparecem aqui.</div>',
                    unsafe_allow_html=True)
        st.stop()

    # 1) Get the comments to classify
    likes = None
    if mode == MODE_YOUTUBE:
        video_id = get_video_id(link)
        if not video_id:
            st.warning("Não reconheci o link. Usa um link do tipo https://www.youtube.com/watch?v=...")
            st.stop()
        try:
            with st.spinner("A recolher comentários do YouTube..."):
                youtube_comments = get_comments(video_id, max_comments=n_comments)
        except Exception as e:
            st.error("Não foi possível obter os comentários. Confirma a chave YOUTUBE_API_KEY no ficheiro .env "
                     f"e se o vídeo tem os comentários ativos. Detalhe: {str(e)[:150]}")
            st.stop()
        comments = [c["text"] for c in youtube_comments]
        likes = [c["likes"] for c in youtube_comments]
    elif mode == MODE_LINES:
        comments = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        comments = split_sentences(text)

    if not comments:
        st.warning("Não há comentários para classificar.")
        st.stop()

    # 2) Classify each comment
    results = []
    progress = st.progress(0, text="A classificar...")
    for i, comment in enumerate(comments, start=1):
        try:
            sentiment = classify(comment)
        except Exception as e:
            st.error("O modelo não conseguiu responder. Confirma que o Ollama está aberto e que o modelo "
                     f"foi descarregado (ollama pull {MODEL}). Detalhe: {str(e)[:150]}")
            break
        results.append((comment, sentiment))
        progress.progress(i / len(comments), text=f"A classificar... {i}/{len(comments)}")
    progress.empty()

    # 3) Show the results
    if results:
        st.markdown(summary(results), unsafe_allow_html=True)
        if mode == MODE_TEXT:
            st.markdown(highlighted_text(results), unsafe_allow_html=True)
            st.caption("Frase a frase:")
        boxes = ""
        for i, (comment, sentiment) in enumerate(results):
            boxes += colored_box(comment, sentiment, likes[i] if likes else None)
        st.markdown(boxes, unsafe_allow_html=True)
        st.caption(f"Modelo: {MODEL_NAME} · prompt: few-shot")