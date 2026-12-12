'''
prompts.py

Prompts (version 2), shared by every model, so all of them use exactly the same text.

Changes from version 1 (after the error analysis showed that neutral comments
were almost always misclassified, mostly as negative):
    - a clearer definition of neutral: in GoEmotions, neutral includes facts,
      information and opinions or disagreements written in a calm tone;
    - a rule against guessing emotions from the topic of the comment;
    - few-shot: 3 examples per label instead of 2 (new examples from the TRAINING set);
    - chain-of-thought: the reasoning has two steps (is an emotion clearly
      expressed? if so, which one?).

Also has the functions that read the model's answer.
'''

# Labels and what they mean (used by definitions, few-shot and chain-of-thought)
LABELS = (
    "Classify the sentiment of this Reddit comment into one of four labels:\n"
    "- positive: the author expresses a positive emotion, such as admiration, amusement "
    "(e.g. jokes, \"lol\"), approval, caring, desire, excitement, gratitude, joy, love, "
    "optimism, pride or relief\n"
    "- negative: the author expresses a negative emotion, such as anger, annoyance, "
    "disappointment, disapproval, disgust, embarrassment, fear, grief, nervousness, "
    "remorse or sadness\n"
    "- ambiguous: the author expresses confusion, curiosity (genuinely wondering or asking "
    "about something), realization or surprise\n"
    "- neutral: the author does not clearly express any emotion. This includes facts, "
    "information, descriptions, and opinions or disagreements written in a calm, "
    "matter-of-fact tone\n\n"
    "Important: neutral is very common. Only choose positive, negative or ambiguous when an "
    "emotion is clearly expressed in the text. Do not guess emotions from the topic: a comment "
    "about a bad or sad topic is not negative unless the author shows a feeling about it.\n\n"
)

ANSWER = "Answer with one word only: positive, negative, ambiguous or neutral.\n\n"

# Examples from the GoEmotions TRAINING set (3 per label), with a short two-step reasoning
EXAMPLES = [
    ("I didn't get it the first time, thank you for replying me.", "positive",
     "Yes, the author thanks someone, which is gratitude."),
    ("Hope you feel better and you’re on the way a speedy recovery.", "positive",
     "Yes, the author hopes for someone's recovery, which is optimism and caring."),
    ("Lol. The majority of military jobs aren’t combat related.", "positive",
     "Yes, the \"Lol\" shows the author finds it funny, which is amusement."),
    ("You've added nothing to this conversation and just repeated what everybody else. "
     "Thanks for wasting my time.", "negative",
     "Yes, the author is irritated (the \"thanks\" is sarcastic), which is annoyance."),
    ("PayPal is fucking pricey. 500 bucks to Mexico cost me 60$", "negative",
     "Yes, the author is angry about the price, which is anger."),
    ("It's so focused on the presenter and he is so unengaging it's painful.", "negative",
     "Yes, the author finds it painful to watch, which is disappointment."),
    ("What kind of prison sentence would he get in Australia for that?", "ambiguous",
     "Yes, the author genuinely wants to know something, which is curiosity."),
    ("I have no idea what that means.", "ambiguous",
     "Yes, the author does not understand, which is confusion."),
    ("That's an unexpected pair of fighters.", "ambiguous",
     "Yes, the author did not expect it, which is surprise."),
    ("Magic city is a strip club in ATL if you didn't know.", "neutral",
     "No, the author only gives information."),
    ("He's most likely been misinformed", "neutral",
     "No, the author gives an opinion in a calm tone, without showing a feeling."),
    ("No, I mean actual policies. Not self-described image.", "neutral",
     "No, the author clarifies their point calmly, without showing a feeling."),
]


def examples_block(with_reasoning=False):
    block = "Examples:\n"
    for text, sentiment, reasoning in EXAMPLES:
        block += f"Comment: {text}\n"
        if with_reasoning:
            block += f"Reasoning: Is an emotion clearly expressed? {reasoning}\n"
        block += f"Sentiment: {sentiment}\n\n"
    return block


PROMPTS = {
    # Zero-shot: only the labels (and when to use neutral)
    "zero_shot": (
        "Classify the sentiment of this Reddit comment as positive, negative, ambiguous or neutral. "
        "Use neutral when the comment does not clearly express an emotion. "
        "Answer with one word only.\n\n"
        "Comment: {comment}"
    ),

    # Definitions: what each label means
    "definitions": LABELS + ANSWER + "Comment: {comment}",

    # Few-shot: definitions + 3 examples per label
    "few_shot": LABELS + examples_block() + ANSWER + "Comment: {comment}\nSentiment:",

    # Chain-of-thought: definitions + examples with a two-step reasoning
    "chain_of_thought": (
        LABELS
        + "Think in two steps. First: is an emotion clearly expressed? If not, the answer is neutral. "
        "Second: if it is, which emotion is it, and which label does it belong to? "
        "Write your reasoning in one or two sentences. Then, on the last line, write 'Sentiment:' "
        "followed by one word only: positive, negative, ambiguous or neutral.\n\n"
        + examples_block(with_reasoning=True)
        + "Comment: {comment}\nReasoning:"
    ),
}


def parse_answer(text):
    """Keep only the first word of the answer: 'Negative.' -> 'negative'."""
    words = text.strip().lower().split()
    return words[0].strip(".*,:!'\"") if words else "invalid"


def parse_reasoning(text):
    """Chain-of-thought: the answer is after the last 'Sentiment:'; everything before it is the reasoning."""
    text = text.strip()
    position = text.lower().rfind("sentiment:")
    if position == -1:
        return "invalid", text  # the model did not follow the format
    reasoning = text[:position].strip()
    answer = text[position + len("sentiment:"):].strip()
    return parse_answer(answer), reasoning
