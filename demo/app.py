"""Demo: persuasion detection in Ukrainian parliamentary speech (Gradio, runs on a Hugging Face Space or locally).

Paste a speech excerpt: it is split into sentences (the unit the models were trained on), every attached
detection model scores each sentence, and the persuasive ones are highlighted side by side.

Attach a model by putting its Hugging Face Hub id (or a local folder) into DETECTORS / CLASSIFIER below.
Private repos work if the HF_TOKEN environment variable (a Space secret) holds a read token.
"""
import json
import re
from html import escape
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from transformers import pipeline

try:  # Hugging Face ZeroGPU (the free tier for Gradio Spaces): a GPU is attached only while a @spaces.GPU function runs
    import spaces
    ON_ZEROGPU, gpu, DEVICE = True, spaces.GPU, "cuda"
except ImportError:  # locally: CPU, no decorator
    ON_ZEROGPU, gpu, DEVICE = False, (lambda f: f), -1

# ---- Models: fill in "repo" when a model is uploaded; None = empty slot ----
DETECTORS = [
    {"name": "Trained on translated Polish", "repo": "vivtrea/xlmr-large-uk-persuasion-detection-pl-translated"},
    # base, not large: the large ParlaMint run was undertrained (validation F1 0 in 2 of 4 epochs)
    {"name": "Trained on ParlaMint-UA (LLM labels)", "repo": "vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm"},
    {"name": "Trained on source 3", "repo": None},
]
# Subtask 2: multi-label model over the 25 techniques. Large trained on translated Polish: PL test micro F1 0.26, macro F1 0.20
CLASSIFIER = "vivtrea/xlmr-large-uk-persuasion-techniques-pl-translated"
CLASSIFIER_THRESHOLD = 0.3  # the shared-task baseline threshold
# the per-technique thresholds stored in the config (tuned on 224 validation rows) scored lower on the test set, so off
USE_TUNED_THRESHOLDS = False
MAX_TECHNIQUES = 3  # show at most the 3 most likely techniques per sentence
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
    return pipeline("text-classification", model=repo, top_k=None, device=DEVICE, **kwargs)


def persuasive_prob(scores):
    """P(persuasive) whatever the label names are: 'persuasive' (id2label set) or 'LABEL_1' (default)."""
    for s in scores:
        if s["label"].lower() in ("persuasive", "label_1", "1"):
            return s["score"]
    raise ValueError(f"no persuasive label in {scores}")


if ON_ZEROGPU:  # load at startup: downloading inside a @spaces.GPU call would use up its time limit
    for d in DETECTORS:
        if d["repo"]:
            load(d["repo"])
    if CLASSIFIER:
        load(CLASSIFIER, multi_label=True)


def analyze(text):
    sents = split_sentences(text or "")
    probs = {}
    for d in DETECTORS:
        if d["repo"] and sents:
            out = load(d["repo"])(sents, truncation=True, max_length=MAX_LEN)
            probs[d["name"]] = [persuasive_prob(o) for o in out]
    techniques = None
    if CLASSIFIER and sents:
        clf = load(CLASSIFIER, multi_label=True)
        thr = (getattr(clf.model.config, "label_thresholds", None) or {}) if USE_TUNED_THRESHOLDS else {}
        out = clf(sents, truncation=True, max_length=MAX_LEN)
        # (technique, probability) pairs above the threshold, most likely first
        techniques = [sorted([(s["label"], s["score"]) for s in o if s["score"] >= thr.get(s["label"], CLASSIFIER_THRESHOLD)],
                             key=lambda x: -x[1])[:MAX_TECHNIQUES] for o in out]
    return {"sentences": sents, "probs": probs, "techniques": techniques}


# ---- Rendering: retro "pixel" style. Results are plain HTML with inline styles, so they look the same in gradio 5 and 6 ----
INK, PAPER, CREAM, CLAY = "#1f1d1a", "#fffdf8", "#f4efe6", "#d97757"  # text, cards, page, accent (Claude terracotta)
BLUE, AMBER_TEXT = "#4f6fd0", "#b45309"  # neutral, persuasive text
PIXEL = "'Press Start 2P', monospace"
GROUP_COLOR = {"Attack on Reputation": "#e5484d", "Justification": "#3e63dd", "Distraction": "#f76b15",
               "Simplification": "#8e4ec6", "Call": "#12a594", "Manipulative Wording": "#d6409f"}
CELLS = 20  # pixels per bar, 0.05 each


def short(name):
    n = name.removeprefix("Trained on ")
    return n[:1].upper() + n[1:]


def chip(text, color):
    return (f'<span style="display:inline-block;padding:2px 8px;margin:2px 6px 2px 0;font-size:12px;font-weight:700;'
            f'background:{color}1a;color:{color};border:2px solid {color}">{escape(text)}</span>')


def technique_chips(ts):
    """ts: technique names, or (name, probability) pairs from the classifier."""
    return "".join(chip(t.replace("_", " ") if isinstance(t, str) else f"{t[0].replace('_', ' ')} P={t[1]:.2f}",
                        GROUP_COLOR.get(GROUP_OF.get(t if isinstance(t, str) else t[0]), INK)) for t in ts)


def mix(a, b, t):
    a, b = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def cell_color(pos, threshold):
    """Blue below the threshold; past it, yellow -> amber -> red the further past it is."""
    if pos < threshold:
        return BLUE
    t = (pos - threshold) / max(1 - threshold, 1e-6)
    return mix("#f5c542", "#f59e0b", t * 2) if t < 0.5 else mix("#f59e0b", "#e5484d", t * 2 - 1)


def bar(p, threshold):
    """A bar of CELLS pixels; filled up to P, with an ink divider at the threshold."""
    filled, cut = round(p * CELLS), round(threshold * CELLS)
    out = []
    for i in range(CELLS):
        if i == cut:
            out.append(f'<span title="threshold {threshold:.2f}" style="display:inline-block;width:3px;height:18px;'
                       f'background:{INK};margin:0 2px;vertical-align:middle"></span>')
        color = cell_color((i + 0.5) / CELLS, threshold) if i < filled else "#e6dfd2"
        out.append(f'<span style="display:inline-block;width:10px;height:14px;margin-right:2px;background:{color};'
                   f'vertical-align:middle"></span>')
    return f'<span style="white-space:nowrap">{"".join(out)}</span>'


def annotated(name, p, sents, threshold):
    """The excerpt as flowing text; sentences at or above the threshold are highlighted, stronger for higher P."""
    parts = []
    for i, (s, x) in enumerate(zip(sents, p)):
        num = f'<span style="font-family:{PIXEL};font-size:8px;opacity:.5;margin-right:3px">{i + 1}</span>'
        if x >= threshold:
            alpha = 0.25 + 0.6 * (x - threshold) / max(1 - threshold, 1e-6)
            parts.append(f'{num}<mark title="P = {x:.2f}" style="background:rgba(245,158,11,{alpha:.2f});color:inherit;'
                         f'padding:1px 2px;border-bottom:3px solid #f59e0b">{escape(s)}</mark>')
        else:
            parts.append(f'{num}<span title="P = {x:.2f}">{escape(s)}</span>')
    return (f'<div style="margin-bottom:14px"><div style="font-size:12px;font-weight:700;margin-bottom:4px">'
            f'&gt; {escape(short(name))}</div><div style="font-size:14px;line-height:1.9">{" ".join(parts)}</div></div>')


def box(inner, pad="12px 14px", bg=PAPER):
    return (f'<div style="background:{bg};border:2px solid {INK};box-shadow:4px 4px 0 {INK};padding:{pad};'
            f'margin:0 4px 14px 0;color:{INK}">{inner}</div>')


def section(title):
    return (f'<div style="font-family:{PIXEL};font-size:11px;color:{CLAY};margin:22px 0 10px">'
            f'&#9612; {escape(title)}</div>')


def card(i, sentence, state, threshold):
    gold = GOLD.get(sentence)
    rows = ""
    for name, p in state["probs"].items():
        x = p[i]
        verdict, color = ("PERSUASIVE", AMBER_TEXT) if x >= threshold else ("NEUTRAL", BLUE)
        rows += (f'<div style="display:flex;align-items:center;gap:12px;margin-top:8px;flex-wrap:wrap">'
                 f'<span style="width:190px;font-size:12px">{escape(short(name))}</span>{bar(x, threshold)}'
                 f'<span style="font-size:12px;font-weight:700;color:{color}">P={x:.2f} {verdict}</span></div>')
    extra = ""
    if gold is not None:
        extra += ('<div style="margin-top:10px;font-size:12px"><b>HUMAN GOLD:</b> '
                  + (technique_chips(gold) if gold else chip("neutral", BLUE)) + "</div>")
    if state["techniques"] is not None:
        ts = state["techniques"][i]
        extra += ('<div style="margin-top:6px;font-size:12px"><b>PREDICTED:</b> '
                  + (technique_chips(ts) if ts else '<span style="opacity:.6">none</span>') + "</div>")
    head_ = (f'<div style="font-size:14px;line-height:1.6"><span style="font-family:{PIXEL};font-size:9px;'
             f'color:{CLAY};margin-right:8px">#{i + 1}</span>{escape(sentence)}</div>')
    return box(head_ + rows + extra)


def tile(name, p, threshold, repo):
    """Scoreboard tile per model: how many sentences it calls persuasive."""
    if p is None:
        body = (f'<div style="font-family:{PIXEL};font-size:16px;margin:8px 0;opacity:.35">--</div>'
                f'<div style="font-size:11px;opacity:.6">{"no model attached" if not repo else "not analyzed"}</div>')
    else:
        n = sum(x >= threshold for x in p)
        body = (f'<div style="font-family:{PIXEL};font-size:18px;margin:8px 0;color:{AMBER_TEXT if n else BLUE}">{n}/{len(p)}</div>'
                f'<div style="font-size:11px">persuasive sentences</div>')
    return (f'<div style="flex:1;min-width:180px;background:{PAPER};border:2px solid {INK};box-shadow:4px 4px 0 {INK};'
            f'padding:10px 12px;color:{INK}"><div style="font-size:11px;font-weight:700">{escape(short(name))}</div>{body}</div>')


def render(state, threshold):
    sents, probs = state["sentences"], state["probs"]
    if not sents:
        return box(f'<span style="font-family:{PIXEL};font-size:10px">&gt; READY_</span><br><br>'
                   f'<span style="font-size:13px">Paste a speech excerpt or pick an example, then press ANALYZE.</span>'), None

    tiles = "".join(tile(d["name"], probs.get(d["name"]), threshold, d["repo"]) for d in DETECTORS)
    legend = (f'P = the model\'s probability that a sentence contains a persuasion technique. Pixels past the black '
              f'threshold divider ({threshold:.2f}) turn yellow &rarr; amber &rarr; red. Hover highlighted text to see P.')
    if state["techniques"] is None:
        legend += " Technique classification (Subtask 2): not attached yet."
    else:
        legend += (f" PREDICTED = the classifier's (Subtask 2) most likely techniques with P &ge; {CLASSIFIER_THRESHOLD}, "
                   f"at most {MAX_TECHNIQUES}, coloured by group.")
    html = (f'<div style="color:{INK}">'
            f'<div style="display:flex;gap:14px;flex-wrap:wrap;margin:4px 4px 10px 0">{tiles}</div>'
            f'<div style="font-size:11px;opacity:.7;margin-bottom:4px">{legend}</div>'
            + section("ANNOTATED TEXT") + box("".join(annotated(n, p, sents, threshold) for n, p in probs.items())
                                              or '<span style="opacity:.6">No model attached.</span>')
            + section("SENTENCE DETAILS") + "".join(card(i, s, state, threshold) for i, s in enumerate(sents))
            + "</div>")

    table = pd.DataFrame({"#": range(1, len(sents) + 1), "Sentence": sents})
    gold = [GOLD.get(s) for s in sents]
    if any(g is not None for g in gold):
        table["Human gold"] = ["not annotated" if g is None else ("neutral" if not g else ", ".join(g)) for g in gold]
    for name, p in probs.items():
        table[f"P(persuasive): {short(name)}"] = [round(x, 2) for x in p]
    if state["techniques"] is not None:
        table["Techniques (predicted)"] = [", ".join(f"{t} ({p:.2f})" for t, p in ts) for ts in state["techniques"]]
    return html, table


HEADER = (f'<div style="background:{PAPER};border:2px solid {INK};box-shadow:6px 6px 0 {INK};padding:18px 20px;color:{INK};margin:0 6px 4px 0">'
          f'<div style="font-family:{PIXEL};font-size:18px;line-height:1.5;color:{CLAY}">PERSUASION DETECTOR'
          f'<span class="blink">_</span></div>'
          f'<div style="font-size:13px;margin-top:8px">Persuasion techniques in Ukrainian parliamentary speech. Paste a '
          f'Verkhovna Rada excerpt: it is split into sentences, and each model estimates how likely every sentence is to '
          f'contain a persuasion technique (SlavicNLP 2025 taxonomy).</div>'
          f'<div style="margin-top:10px">{chip("XLM-RoBERTa", BLUE)}{chip("Subtask 1: detection", AMBER_TEXT)}{chip("Subtask 2: 25 techniques", "#8e4ec6")}'
          f'{chip("UCU NLP 2026", CLAY)}</div></div>')

THEME = gr.themes.Base(
    radius_size=gr.themes.sizes.radius_none,
    font=[gr.themes.GoogleFont("JetBrains Mono"), gr.themes.GoogleFont("Press Start 2P"), "monospace"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill=CREAM,
    body_text_color=INK,
    background_fill_primary=PAPER,
    background_fill_secondary=CREAM,
    block_background_fill=PAPER,
    block_border_color=INK, block_border_width="2px",
    block_shadow=f"4px 4px 0 {INK}",
    block_label_text_color=INK,
    block_title_text_color=INK,
    border_color_primary=INK,
    input_background_fill=PAPER,
    input_border_color=INK, input_border_width="2px",
    button_primary_background_fill=CLAY,
    button_primary_background_fill_hover="#c4623f",
    button_primary_text_color="#ffffff",
    button_primary_border_color=INK,
    button_secondary_background_fill=PAPER,
    button_secondary_text_color=INK,
    button_secondary_border_color=INK,
    button_border_width="2px",
    slider_color=CLAY,
    color_accent=CLAY, color_accent_soft="#f6dccf",
    table_even_background_fill=PAPER, table_odd_background_fill=CREAM, table_border_color=INK, table_text_color=INK,
)
# dark mode = light mode: copy every light value onto its *_dark twin (tables, labels, inputs...), so the
# retro look does not flip with the visitor's system theme
for _name in [n for n in vars(THEME) if n.endswith("_dark") and hasattr(THEME, n[:-5])]:
    setattr(THEME, _name, getattr(THEME, _name[:-5]))
CSS = f"""
.gradio-container {{ max-width: 980px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}
button.primary {{ font-family: {PIXEL} !important; font-size: 12px !important; box-shadow: 4px 4px 0 {INK} !important; }}
button.primary:active {{ transform: translate(4px, 4px); box-shadow: none !important; }}
.plain {{ border: none !important; box-shadow: none !important; background: transparent !important; padding: 0 !important; }}
.blink {{ animation: blink 1s steps(1) infinite; }}
@keyframes blink {{ 50% {{ opacity: 0; }} }}
"""
STYLE = {"theme": THEME, "css": CSS}
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6  # gradio 6 takes theme/css in launch(), gradio 5 in Blocks()

with gr.Blocks(title="Persuasion detector: Ukrainian parliamentary speech", **({} if GRADIO_6 else STYLE)) as demo:
    gr.HTML(HEADER, elem_classes="plain")
    text = gr.Textbox(label="Speech excerpt (Ukrainian)", lines=5)
    gr.Examples([[e["text"]] for e in EXAMPLES], inputs=[text], label="Examples from the gold test set",
                example_labels=[f"{e['date']}: {'persuasive' if e['gold'] else 'neutral'} (gold)" for e in EXAMPLES])
    with gr.Row(equal_height=True):
        button = gr.Button("Analyze", variant="primary", scale=1)
        threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold", scale=3)

    result = gr.HTML(render({"sentences": [], "probs": {}, "techniques": None}, 0.5)[0], elem_classes="plain")
    with gr.Accordion("Scores as a table", open=False):
        table = gr.Dataframe(wrap=True)
    gr.Markdown(
        "*Models: XLM-RoBERTa fine-tuned on 2,236 sentences per training source. Scores are per sentence; "
        "context is not used. 'Human gold' is shown only for the annotated sentence of a built-in example "
        "(labels both annotators agreed on).*")

    state = gr.State({"sentences": [], "probs": {}, "techniques": None})

    @gpu  # on the event handler itself: ZeroGPU only detects decorated functions that Gradio events call directly
    def analyze_and_render(text, threshold):
        new_state = analyze(text)
        return (new_state, *render(new_state, threshold))

    # one step, so the results show a spinner while the models run
    button.click(analyze_and_render, [text, threshold], [state, result, table])
    text.submit(analyze_and_render, [text, threshold], [state, result, table])
    threshold.change(render, [state, threshold], [result, table])  # re-threshold without re-running the models

if __name__ == "__main__":
    demo.launch(**(STYLE if GRADIO_6 else {}))
