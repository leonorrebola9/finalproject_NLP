'''
app.py

Sentiment marker for social media comments (interface in Portuguese).
The sidebar has the settings; the main page has the input and the results.
Three sources of comments:
    - comments of a YouTube video, collected with the YouTube Data API v3
    - comments written by the user (one per line)
    - running text, split into sentences
Each comment is shown with the color of its sentiment:
    red = negative, green = positive, yellow = ambiguous, gray = neutral
The prompt stays in English (it is the one evaluated on GoEmotions).

Uses the best model (Mistral 7B) and the best prompt (chain-of-thought) from the evaluation.
The prompt text comes from src/llm_scripts/prompts.py, so the app uses exactly the
prompt that was evaluated. The model's reasoning is shown under each comment.

Run with:  python -m streamlit run app.py
'''

import html
import os
import re
import sys
import time
import altair as alt
import ollama
import pandas as pd
import streamlit as st

# Functions to get comments from YouTube (src/youtube/youtube_api.py)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "src", "youtube"))
from youtube_api import get_video_id, get_comments

# Functions to group comments into topics (src/topics/topics.py)
sys.path.append(os.path.join(HERE, "src", "topics"))
from topics import find_topics, name_topic

# The evaluated prompts (src/llm_scripts/prompts.py)
sys.path.append(os.path.join(HERE, "src", "llm_scripts"))
from prompts import PROMPTS, parse_reasoning

# Best model and best prompt in the evaluation
MODEL_NAME = "Mistral 7B (Mistral AI)"
MODEL = "mistral:7b"
STRATEGY = "chain_of_thought"  # best prompt in the evaluation

# Sources of comments
YOUTUBE = "Vídeo do YouTube"
LINES = "Escrever comentários"
TEXT = "Texto corrido"

# Background color, accent color and label of each sentiment
COLORS = {
    "negative":  ("#FDECEC", "#D64545", "Negativo"),
    "positive":  ("#E8F6EE", "#2E9E5B", "Positivo"),
    "ambiguous": ("#FFF6E0", "#E0A100", "Ambíguo"),
    "neutral":   ("#F1F0F6", "#8E8AA8", "Neutro"),
    "unknown":   ("#FFFFFF", "#C9C6DA", "Desconhecido"),
}
SENTIMENTS = ["negative", "positive", "ambiguous", "neutral"]

# Colors of the topics (clusters)
TOPIC_COLORS = ["#3E8E8E", "#4A6FD1", "#E08E3C", "#7B3FA0", "#8C6D3F", "#2F4858"]  # no reds (red = negative)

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

# ---------- Classification ----------

def clean(label):
    """If the model answers with an emotion name (e.g. 'amusement'), convert it to its sentiment."""
    label = EMOTION_TO_SENTIMENT.get(label, label)  # "amusement" -> "positive"
    return label if label in COLORS else "unknown"


def split_sentences(text):
    """Split a text into sentences: after . ! ? or … followed by a space, and at line breaks."""
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def classify(comment):
    """Returns (sentiment, reasoning) for one comment."""
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPTS[STRATEGY].format(comment=comment)}],
        options={"temperature": 0, "num_predict": 300},  # same answer every time; room for the reasoning
    )
    label, reasoning = parse_reasoning(response["message"]["content"])
    return clean(label), reasoning


def classify_all(comments, source, likes=None):
    """Classify the comments and save the results, so they stay on screen."""
    if not comments:
        st.warning("Não há comentários para classificar.")
        return
    start = time.time()
    results = []
    progress = st.progress(0, text="A classificar...")
    for i, comment in enumerate(comments):
        try:
            sentiment, reasoning = classify(comment)
        except Exception as e:
            st.error("O modelo não conseguiu responder. Confirma que o Ollama está aberto e que o modelo "
                     f"foi descarregado (ollama pull {MODEL}). Detalhe: {str(e)[:150]}")
            break
        results.append({"text": comment, "sentiment": sentiment, "reasoning": reasoning,
                         "likes": likes[i] if likes else None})
        seconds = (time.time() - start) / (i + 1)  # average time per comment so far
        left = round(seconds * (len(comments) - i - 1))
        progress.progress((i + 1) / len(comments),
                          text=f"A classificar... {i + 1}/{len(comments)} (faltam cerca de {left} s)")
    progress.empty()
    if results:
        st.session_state.results = pd.DataFrame(results)
        st.session_state.source = source
        st.session_state.seconds = time.time() - start


# ---------- HTML pieces ----------

def colored_box(comment, sentiment, likes=None, reasoning=None):
    background, accent, label = COLORS[sentiment]
    extra = f'<span class="likes">👍 {int(likes)}</span>' if likes is not None and not pd.isna(likes) else ""
    why = ""
    if isinstance(reasoning, str) and reasoning.strip():  # the model's reasoning, hidden until clicked
        why = (f'<details class="why"><summary>Porquê?</summary>'
               f'{html.escape(reasoning.removeprefix("Reasoning:").strip())}</details>')
    return (
        f'<div class="card" style="background:{background}; border-left:5px solid {accent};">'
        f'<span class="tag" style="background:{accent};">{label}</span>{extra}'
        f'<div class="comment">{html.escape(comment)}</div>{why}</div>'
    )


def highlighted_text(df):
    """The whole text, with each sentence highlighted in the color of its sentiment."""
    spans = ""
    for sentence, sentiment in zip(df["text"], df["sentiment"]):
        background, accent, label = COLORS[sentiment]
        spans += (f'<span class="hl" style="background:{background}; border-bottom:3px solid {accent};" '
                  f'title="{label}">{html.escape(sentence)}</span> ')
    return f'<div class="paragraph">{spans}</div>'


def summary(df):
    """Small cards with how many comments of each sentiment (and the percentage)."""
    cards = ""
    for s in SENTIMENTS:
        _, accent, label = COLORS[s]
        count = int((df["sentiment"] == s).sum())
        pct = round(100 * count / len(df))
        cards += (f'<div class="stat"><div class="dot" style="background:{accent};"></div>'
                  f'<div><div class="stat-value">{count}</div>'
                  f'<div class="stat-label">{label} · {pct}%</div></div></div>')
    return f'<div class="stats">{cards}</div>'


def bar_chart(values, axis_title):
    """Bar chart with one bar per sentiment, in the colors of the app."""
    data = pd.DataFrame({
        "Sentimento": [COLORS[s][2] for s in SENTIMENTS],
        "Valor": [values.get(s, 0) for s in SENTIMENTS],
        "Cor": [COLORS[s][1] for s in SENTIMENTS],
    })
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("Sentimento", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Valor", title=axis_title, axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("Cor", scale=None, legend=None),
        tooltip=["Sentimento", "Valor"],
    ).properties(height=280)
    st.altair_chart(chart, use_container_width=True)


@st.cache_data(show_spinner=False)
def get_topics(texts, n_topics):
    """Group the comments into topics and name each one (saved, so it only runs once)."""
    labels, points, silhouette = find_topics(list(texts), n_topics)
    groups = [[t for t, label in zip(texts, labels) if label == k] for k in range(n_topics)]
    names = []
    for k, group in enumerate(groups):
        others = [t for t, label in zip(texts, labels) if label != k]
        names.append(f"{k + 1}. {name_topic(group, others)}")
    return [names[label] for label in labels], points, names, silhouette


def topics_chart(df, names):
    """Horizontal bars (each topic = 100%): percentage of each sentiment in each topic."""
    data = df.groupby(["topic", "sentiment"]).size().reset_index(name="Comentários")
    data["Percentagem"] = data["Comentários"] / data.groupby("topic")["Comentários"].transform("sum")
    data["Sentimento"] = data["sentiment"].map(lambda s: COLORS[s][2])
    labels = [COLORS[s][2] for s in SENTIMENTS]
    chart = alt.Chart(data).mark_bar(size=26).encode(
        y=alt.Y("topic", sort=names, title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=300, labelFontSize=13)),
        x=alt.X("Percentagem", stack="normalize", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("Sentimento", scale=alt.Scale(domain=labels, range=[COLORS[s][1] for s in SENTIMENTS]),
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("sentiment_order:Q"),
        tooltip=[alt.Tooltip("topic", title="Tema"), "Sentimento", "Comentários",
                 alt.Tooltip("Percentagem", format=".0%")],
    ).transform_calculate(
        sentiment_order=f"indexof({labels}, datum.Sentimento)"
    ).properties(height=60 * len(names) + 40)
    st.altair_chart(chart, use_container_width=True)


def topic_card(name, group, color):
    """Card with the name of the topic, its main sentiment and the 2 comments with more likes."""
    n = len(group)
    counts = group["sentiment"].value_counts()
    main = counts.idxmax()
    pct = round(100 * counts.max() / n)
    minibar = "".join(f'<div style="width:{100 * counts.get(s, 0) / n}%; background:{COLORS[s][1]};"></div>'
                      for s in SENTIMENTS)
    examples = ""
    for r in group.sort_values("likes", ascending=False).head(2).itertuples():
        text = r.text if len(r.text) <= 140 else r.text[:137] + "..."
        examples += (f'<div class="example" style="border-left:3px solid {COLORS[r.sentiment][1]};">'
                     f'{html.escape(text)} <span class="example-likes">👍 {int(r.likes)}</span></div>')
    return (
        f'<div class="topic-card" style="border-top:5px solid {color};">'
        f'<div class="topic-name">{html.escape(name)}</div>'
        f'<div class="topic-meta">{n} comentários · sobretudo <b style="color:{COLORS[main][1]};">'
        f'{COLORS[main][2].lower()}</b> ({pct}%)</div>'
        f'<div class="minibar">{minibar}</div>'
        f'<div class="topic-meta">Comentários com mais likes:</div>{examples}</div>'
    )


def map_chart(df, names, color_by):
    """Map of the comments in 2D: comments that are close talk about similar things."""
    data = df.copy()
    data["Sentimento"] = data["sentiment"].map(lambda s: COLORS[s][2])
    data["Comentário"] = data["text"].str.slice(0, 120)
    if color_by == "Tema":
        color = alt.Color("topic", title=None, legend=alt.Legend(orient="bottom", columns=2, labelLimit=300),
                          scale=alt.Scale(domain=names, range=TOPIC_COLORS[:len(names)]))
    else:
        labels = [COLORS[s][2] for s in SENTIMENTS]
        color = alt.Color("Sentimento", title=None, legend=alt.Legend(orient="bottom"),
                          scale=alt.Scale(domain=labels, range=[COLORS[s][1] for s in SENTIMENTS]))
    chart = alt.Chart(data).mark_circle(size=110, opacity=0.85).encode(
        x=alt.X("x", axis=None), y=alt.Y("y", axis=None), color=color,
        tooltip=["Comentário", "topic", "Sentimento"],
    ).properties(height=420)
    st.altair_chart(chart, use_container_width=True)


def section(title):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
h1 {color: #CC0000 !important; margin-bottom: 0 !important;}
.subtitle {color: #3F3F3F; font-size: 1.05rem; margin: 2px 0 8px 0;}
.legend {display: flex; gap: 18px; flex-wrap: wrap;}
.legend span {display: inline-flex; align-items: center; gap: 6px; font-size: 0.92rem; color: #3F3F3F;}
.legend i {width: 11px; height: 11px; border-radius: 50%; display: inline-block;}
.section {font-size: 1.2rem; font-weight: 600; color: #0F0F0F; border-left: 4px solid #CC0000; padding-left: 10px; margin: 6px 0 8px 0;}
.card {padding: 12px 16px; margin: 10px 0; border-radius: 10px;
       box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);}
.tag {color: white; font-size: 0.75rem; font-weight: 600; padding: 2px 10px;
      border-radius: 999px; letter-spacing: 0.3px;}
.paragraph {background: white; border-radius: 12px; padding: 18px 20px; line-height: 2.1;
            font-size: 1.05rem; color: #0F0F0F; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08); margin-bottom: 6px;}
.hl {padding: 3px 4px; border-radius: 4px;}
.why {margin-top: 6px; font-size: 0.85rem; color: #3F3F3F;}
.why summary {cursor: pointer; color: #606060; font-size: 0.8rem;}
.likes {float: right; font-size: 0.82rem; color: #3F3F3F;}
.comment {margin-top: 8px; color: #0F0F0F; font-size: 0.98rem;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 14px 0;}
.stat {background: white; border-radius: 12px; padding: 14px 16px; display: flex; gap: 12px;
       align-items: center; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);}
.dot {width: 12px; height: 12px; border-radius: 50%;}
.stat-value {font-size: 1.6rem; font-weight: 700; color: #0F0F0F; line-height: 1;}
.stat-label {font-size: 0.85rem; color: #606060; margin-top: 2px;}
.empty {background: white; border: 2px dashed #D9D9D9; border-radius: 12px; padding: 36px;
        text-align: center; color: #606060; line-height: 1.8;}
.topic-card {background: white; border-radius: 12px; padding: 14px 16px; height: 100%;
              box-shadow: 0 1px 3px rgba(0, 0, 0, 0.10); margin-bottom: 12px;}
.topic-name {font-size: 1.05rem; font-weight: 700; color: #0F0F0F;}
.topic-meta {font-size: 0.85rem; color: #606060; margin: 4px 0;}
.minibar {display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 8px 0 10px 0;}
.example {font-size: 0.88rem; color: #0F0F0F; background: #F7F7F7; border-radius: 6px;
          padding: 6px 10px; margin-top: 6px;}
.example-likes {color: #606060; font-size: 0.78rem; white-space: nowrap;}
.side-legend {display: flex; flex-direction: column; gap: 6px; font-size: 0.9rem; color: #3F3F3F;}
.side-legend i {width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 8px;}
</style>
"""


# ---------- Page ----------
st.set_page_config(page_title="Marcador de Sentimentos", page_icon="▶️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
# Each filter tag ("Mostrar:") in the color of its sentiment, instead of the theme red
st.markdown("<style>" + "".join(
    f'span[data-tag][aria-label="{label}"] {{background-color: {accent} !important;}}'
    for _, accent, label in COLORS.values()) + "</style>", unsafe_allow_html=True)


# ----- Sidebar: settings -----
with st.sidebar:
    st.markdown("## ▶️ Marcador de Sentimentos")
    st.divider()

    source = st.radio("**Origem dos comentários**", [YOUTUBE, LINES, TEXT])

    if source == YOUTUBE:
        n_comments = st.slider("**Número de comentários**", 10, 200, 100, step=10,
                               help="São recolhidos os comentários mais relevantes do vídeo. "
                                    "Quantos mais comentários, mais demora a classificação.")
        n_topics = st.slider("**Número de temas**", 2, 6, 3,
                             help="Os comentários são agrupados neste número de temas (clusters).")

    st.divider()
    st.markdown("**Cores**")
    st.markdown('<div class="side-legend">' + "".join(
        f'<span><i style="background:{COLORS[s][1]};"></i>{COLORS[s][2]}</span>' for s in SENTIMENTS
    ) + '</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown(f"**Modelo:** {MODEL_NAME}")
    st.caption("Executado localmente com o Ollama, com o prompt chain-of-thought "
               "para melhorar a precisão da classificação. "
               "Foi o melhor modelo na avaliação com o GoEmotions (comentários em inglês), "
               "por isso funciona melhor com textos em inglês.")


# ----- Header -----
st.title("Marcador de Sentimentos")
st.markdown('<p class="subtitle">Comentários de redes sociais marcados com a cor do seu sentimento '
            'por um modelo de linguagem (LLM) local</p>', unsafe_allow_html=True)
st.divider()


# ----- Input (depends on the source chosen in the sidebar) -----
if source == YOUTUBE:
    section("Vídeo a analisar")
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    link = c1.text_input("Link do vídeo do YouTube:", placeholder="https://www.youtube.com/watch?v=...")
    if c2.button("Analisar", type="primary", use_container_width=True):
        video_id = get_video_id(link)
        if not video_id:
            st.warning("Não reconheci o link. Usa um link do tipo https://www.youtube.com/watch?v=...")
        else:
            try:
                with st.spinner("A recolher comentários do YouTube..."):
                    youtube_comments = get_comments(video_id, max_comments=n_comments)
                classify_all([c["text"] for c in youtube_comments], YOUTUBE,
                             likes=[c["likes"] for c in youtube_comments])
            except Exception as e:
                st.error("Não foi possível obter os comentários. Confirma a chave YOUTUBE_API_KEY no ficheiro "
                         f".env e se o vídeo tem os comentários ativos. Detalhe: {str(e)[:150]}")

elif source == LINES:
    section("Comentários a analisar")
    st.text_area("Escreve um comentário por linha:", key="text_lines", height=170,
                 placeholder="This update is amazing, great job!\nWhy does this keep crashing?")
    b1, b2, _, b3 = st.columns([1, 1, 2, 1])
    b1.button("Exemplos", use_container_width=True,
              on_click=lambda: st.session_state.update(text_lines=EXAMPLES))
    b2.button("Limpar", use_container_width=True,
              on_click=lambda: st.session_state.update(text_lines=""))
    if b3.button("Analisar", type="primary", use_container_width=True):
        lines = [line.strip() for line in st.session_state.text_lines.splitlines() if line.strip()]
        classify_all(lines, LINES)

else:
    section("Texto a analisar")
    st.text_area("Escreve ou cola um texto (será dividido em frases):", key="text_paragraph", height=170)
    b1, b2, _, b3 = st.columns([1, 1, 2, 1])
    b1.button("Exemplo", use_container_width=True,
              on_click=lambda: st.session_state.update(text_paragraph=EXAMPLE_TEXT))
    b2.button("Limpar", use_container_width=True,
              on_click=lambda: st.session_state.update(text_paragraph=""))
    if b3.button("Analisar", type="primary", use_container_width=True):
        classify_all(split_sentences(st.session_state.text_paragraph), TEXT)

st.divider()


# ----- Results -----
section("Resultado")

# Only show results that belong to the source chosen in the sidebar
if st.session_state.get("source") != source:
    st.markdown('<div class="empty">Ainda não há resultados.<br>'
                'Preenche o campo acima e carrega em <b>Analisar</b>.</div>', unsafe_allow_html=True)
    st.stop()

df = st.session_state.results
st.markdown(summary(df), unsafe_allow_html=True)
seconds = st.session_state.get("seconds", 0)
st.caption(f"{len(df)} comentários classificados em {seconds:.0f} s ({seconds / len(df):.1f} s por comentário)")

# Choose what to see (a radio keeps the choice when the page reloads, unlike st.tabs)
COMMENTS, TOPICS, CHARTS = "💬 Comentários", "🧩 Temas", "📊 Gráficos"
views = [COMMENTS, TOPICS, CHARTS] if source == YOUTUBE else [COMMENTS, CHARTS]
view = st.radio("Ver:", views, horizontal=True, key="view", label_visibility="collapsed")
st.write("")

if view == COMMENTS:
    if source == TEXT:
        st.markdown(highlighted_text(df), unsafe_allow_html=True)
        st.caption("Frase a frase:")

    f1, f2 = st.columns([3, 1])
    chosen = f1.multiselect("Mostrar:", SENTIMENTS, default=SENTIMENTS, format_func=lambda s: COLORS[s][2])
    order = f2.selectbox("Ordenar por:", ["Ordem original", "Mais likes"]) if source == YOUTUBE else "Ordem original"

    shown = df[df["sentiment"].isin(chosen)]
    if order == "Mais likes":
        shown = shown.sort_values("likes", ascending=False)

    if shown.empty:
        st.info("Nenhum comentário com os sentimentos escolhidos.")
    else:
        st.markdown("".join(colored_box(r.text, r.sentiment, r.likes, r.reasoning) for r in shown.itertuples()),
                    unsafe_allow_html=True)

if view == CHARTS:
    counts = df["sentiment"].value_counts().to_dict()
    if source == YOUTUBE:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Número de comentários por sentimento**")
            bar_chart(counts, "Comentários")
        with c2:
            st.markdown("**Likes recebidos por sentimento**")
            bar_chart(df.groupby("sentiment")["likes"].sum().to_dict(), "Likes")
        st.caption("Os likes mostram que sentimentos são mais apoiados pelos outros utilizadores.")
    else:
        st.markdown("**Número de comentários por sentimento**")
        bar_chart(counts, "Comentários")

if view == TOPICS:
    if len(df) < 2 * n_topics:
        st.info("São precisos mais comentários para os agrupar neste número de temas.")
        st.stop()
    try:
        with st.spinner("A agrupar os comentários por temas..."):
            topic, points, names, silhouette = get_topics(tuple(df["text"]), n_topics)
    except Exception as e:
        st.error("Não foi possível agrupar os comentários. Confirma que descarregaste o modelo "
                 f"de embeddings (ollama pull bge-m3). Detalhe: {str(e)[:150]}")
        st.stop()
    topics_df = df.assign(topic=topic, x=points[:, 0], y=points[:, 1])
    topic_colors = dict(zip(names, TOPIC_COLORS))

    # Quality of the grouping (silhouette score, from -1 to 1)
    if silhouette < 0.1:
        quality = "os temas estão pouco separados (os comentários são parecidos entre si)"
    elif silhouette < 0.25:
        quality = "os temas estão razoavelmente separados"
    else:
        quality = "os temas estão bem separados"
    st.info(f"**Qualidade do agrupamento (silhouette):** {silhouette:.2f} → {quality}. "
            "Varia entre -1 e 1; quanto maior, mais distintos são os temas.")

    # 1) One card per topic
    st.markdown("**Temas encontrados**")
    columns = st.columns(min(3, len(names)))
    for i, name in enumerate(names):
        group = topics_df[topics_df["topic"] == name]
        columns[i % len(columns)].markdown(topic_card(name, group, topic_colors[name]), unsafe_allow_html=True)

    # 2) Sentiment of each topic, in percentage
    st.markdown("**Sentimento em cada tema (%)**")
    topics_chart(topics_df, names)

    # 3) All the comments of each topic
    st.markdown("**Comentários de cada tema**")
    for name in names:
        group = topics_df[topics_df["topic"] == name]
        with st.expander(f"{name} ({len(group)} comentários)"):
            st.markdown("".join(colored_box(r.text, r.sentiment, r.likes, r.reasoning) for r in group.itertuples()),
                        unsafe_allow_html=True)

    # 4) Map of the comments (optional)
    with st.expander("🔍 Ver mapa dos comentários"):
        st.caption("Cada ponto é um comentário. Os modelos transformam cada comentário numa lista de números; "
                   "o mapa resume esses números em duas dimensões. Por isso, os eixos não têm um significado "
                   "próprio: o que importa é a distância. Pontos próximos são comentários parecidos, e "
                   "grupos de pontos da mesma cor bem separados indicam temas bem distintos. "
                   "Passa o rato por cima de um ponto para ver o comentário.")
        color_by = st.radio("Colorir por:", ["Tema", "Sentimento"], horizontal=True)
        map_chart(topics_df, names, color_by)