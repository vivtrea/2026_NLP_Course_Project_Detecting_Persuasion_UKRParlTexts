"""Demo: persuasion detection in Ukrainian parliamentary speech (Gradio, runs on a Hugging Face Space or locally).

Paste a speech excerpt: it is split into sentences (the unit the models were trained on), every attached
detection model scores each sentence, and the persuasive ones are highlighted side by side.

Attach a model by putting its Hugging Face Hub id (or a local folder) into DETECTORS / CLASSIFIER below.
Private repos work if the HF_TOKEN environment variable (a Space secret) holds a read token.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from transformers import pipeline

# ---- Models: fill in "repo" when a model is uploaded; None = empty slot ----
DETECTORS = [
    {"name": "Trained on translated Polish", "repo": "vivtrea/xlmr-large-uk-persuasion-detection-pl-translated"},
    # base, not large: the large ParlaMint run was undertrained (validation F1 0 in 2 of 4 epochs)
    {"name": "Trained on ParlaMint-UA (LLM labels)", "repo": "vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm"},
    {"name": "Trained on source 3", "repo": None},
]
CLASSIFIER = None  # Subtask 2: multi-label model over the 25 techniques (Hub id or folder)
CLASSIFIER_THRESHOLD = 0.3  # sigmoid threshold of the SlavicNLP 2025 baseline
MAX_LEN = 256  # same as in training

GROUPS = {
    "Attack on Reputation": ["Name_Calling-Labeling", "Guilt_by_Association", "Doubt", "Appeal_to_Hypocrisy", "Questioning_the_Reputation"],
    "Justification": ["Flag_Waving", "Appeal_to_Authority", "Appeal_to_Popularity", "Appeal_to_Fear-Prejudice", "Appeal_to_Values"],
    "Distraction": ["Straw_Man", "Whataboutism", "Red_Herring", "Appeal_to_Pity"],
    "Simplification": ["Causal_Oversimplification", "False_Dilemma-No_Choice", "Consequential_Oversimplification", "False_Equivalence"],
    "Call": ["Slogans", "Conversation_Killer", "Appeal_to_Time"],
    "Manipulative Wording": ["Loaded_Language", "Obfuscation-Vagueness-Confusion", "Exaggeration-Minimisation", "Repetition"],
}
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}

# Real Verkhovna Rada excerpts from the gold test set: preceding context + one sentence that both annotators labelled.
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
GOLD = {e["sentence"].strip(): e["gold"] for e in EXAMPLES}


def split_sentences(text):
    # shortcut: regex split on . ! ? … before a capital letter or quote; abbreviations like "т. зв." may split wrongly
    parts = re.split(r'(?<=[.!?…])\s+(?=[«"„(\-–A-ZА-ЯІЇЄҐ0-9])', text.strip())
    return [p.strip() for p in parts if p.strip()]


@lru_cache(maxsize=None)
def load(repo, multi_label=False):
    kwargs = {"function_to_apply": "sigmoid"} if multi_label else {}
    return pipeline("text-classification", model=repo, top_k=None, **kwargs)


def persuasive_prob(scores):
    """P(persuasive) whatever the label names are: 'persuasive' (id2label set) or 'LABEL_1' (default)."""
    for s in scores:
        if s["label"].lower() in ("persuasive", "label_1", "1"):
            return s["score"]
    raise ValueError(f"no persuasive label in {scores}")


def analyze(text):
    sents = split_sentences(text or "")
    probs = {}
    for d in DETECTORS:
        if d["repo"] and sents:
            out = load(d["repo"])(sents, truncation=True, max_length=MAX_LEN)
            probs[d["name"]] = [persuasive_prob(o) for o in out]
    techniques = None
    if CLASSIFIER and sents:
        out = load(CLASSIFIER, multi_label=True)(sents, truncation=True, max_length=MAX_LEN)
        techniques = [[s["label"] for s in o if s["score"] >= CLASSIFIER_THRESHOLD] for o in out]
    return {"sentences": sents, "probs": probs, "techniques": techniques}


def fmt_techniques(ts):
    return ", ".join(f"{t} ({GROUP_OF.get(t, '?')})" for t in ts) if ts else "none"


def render(state, threshold):
    sents, probs = state["sentences"], state["probs"]
    highlights, statuses = [], []
    for d in DETECTORS:
        p = probs.get(d["name"])
        if p is None:
            highlights.append([(s + " ", None) for s in sents])
            statuses.append(f"### {d['name']}\n*No model attached yet.*")
        else:
            highlights.append([(s + " ", "persuasive" if x >= threshold else None) for s, x in zip(sents, p)])
            statuses.append(f"### {d['name']}\n{sum(x >= threshold for x in p)} of {len(p)} sentences persuasive")

    table = pd.DataFrame({"#": range(1, len(sents) + 1), "Sentence": sents})
    for name, p in probs.items():
        table[f"P(persuasive): {name}"] = [round(x, 2) for x in p]
    gold = [GOLD.get(s) for s in sents]
    if any(g is not None for g in gold):
        table["Human gold"] = ["not annotated" if g is None else ("neutral" if not g else ", ".join(g)) for g in gold]

    if state["techniques"] is None:
        tech_md = ("**Technique classification (Subtask 2) is not attached yet.** "
                   "Once a classifier is added, each sentence gets its techniques from the 25-label taxonomy (6 groups).")
    else:
        table["Techniques (predicted)"] = [", ".join(t) for t in state["techniques"]]
        tech_md = "\n".join(f"{i}. {fmt_techniques(t)}" for i, t in enumerate(state["techniques"], 1))
    return (*statuses, *highlights, table, tech_md)


with gr.Blocks(title="Persuasion detection in Ukrainian parliamentary speech") as demo:
    gr.Markdown(
        "# Persuasion techniques in Ukrainian parliamentary speech\n"
        "Paste an excerpt from a Verkhovna Rada speech. It is split into sentences, and each detection model "
        "marks the sentences that contain at least one persuasion technique (SlavicNLP 2025 taxonomy, Subtask 1).")
    text = gr.Textbox(label="Speech excerpt (Ukrainian)", lines=6)
    gr.Examples([[e["text"]] for e in EXAMPLES], inputs=[text],
                example_labels=[f"{e['date']}: {'persuasive' if e['gold'] else 'neutral'} (gold)" for e in EXAMPLES])
    with gr.Row():
        button = gr.Button("Analyze", variant="primary")
        threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold P(persuasive)")

    statuses, highlights = [], []
    with gr.Row():
        for d in DETECTORS:
            with gr.Column():
                statuses.append(gr.Markdown(f"### {d['name']}"))
                highlights.append(gr.HighlightedText(show_label=False, color_map={"persuasive": "red"}, show_legend=False))
    table = gr.Dataframe(label="Per-sentence scores", wrap=True)
    with gr.Accordion("Techniques (Subtask 2)", open=True):
        techniques = gr.Markdown()
    gr.Markdown(
        "*Models: XLM-RoBERTa fine-tuned on 2,236 sentences per training source. Scores are per sentence; "
        "context is not used. 'Human gold' is shown only for the annotated sentence of a built-in example "
        "(labels both annotators agreed on).*")

    state = gr.State({"sentences": [], "probs": {}, "techniques": None})
    outputs = [*statuses, *highlights, table, techniques]
    button.click(analyze, text, state).then(render, [state, threshold], outputs)
    text.submit(analyze, text, state).then(render, [state, threshold], outputs)
    threshold.change(render, [state, threshold], outputs)  # re-threshold without re-running the models

if __name__ == "__main__":
    demo.launch()
