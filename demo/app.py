"""Demo: persuasion detection in Ukrainian parliamentary speech (Gradio, runs on a Hugging Face Space or locally).

Paste a speech excerpt: it is split into sentences (the unit the models were trained on), every attached
detection model scores each sentence, and the persuasive ones are highlighted side by side.

Attach a model by putting its Hugging Face Hub id (or a local folder) into DETECTORS / CLASSIFIERS below.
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
# Every training source has a badge (letter + colour), shown on its detector and its classifier alike
SOURCES = {"Trained on translated Polish": ("A", "#d97757"),
           "Trained on ParlaMint-UA (LLM labels)": ("B", "#0e7490"),
           "Trained on UA persuasion corpus": ("C", "#7c3aed")}
DETECTORS = [  # Subtask 1: persuasive or not
    {"name": "Trained on translated Polish", "size": "large", "repo": "vivtrea/xlmr-large-uk-persuasion-detection-pl-translated"},
    # base, not large: the large ParlaMint run was undertrained (validation F1 0 in 2 of 4 epochs)
    {"name": "Trained on ParlaMint-UA (LLM labels)", "size": "base", "repo": "vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm"},
    # 1,427 Ukrainian parliamentary sentences (private data); its card reports 5-fold CV F1 0.59, not scored on the PL test
    {"name": "Trained on UA persuasion corpus", "size": "large", "repo": "irenkadj/xlmr-large-uk-persuasion-detection"},
]
CLASSIFIERS = [  # Subtask 2: multi-label over the 25 techniques
    # PL test micro F1 0.26, macro F1 0.20 (threshold 0.3)
    {"name": "Trained on translated Polish", "size": "large", "repo": "vivtrea/xlmr-large-uk-persuasion-techniques-pl-translated"},
    {"name": "Trained on ParlaMint-UA (LLM labels)", "size": "base", "repo": "r0mario/xlmr-base-uk-persuasion-techniques-parlamint-llm"},
    {"name": "Trained on UA persuasion corpus", "size": "base", "repo": "irenkadj/xlmr-base-uk-persuasion-techniques"},
]
DETECTION_THRESHOLD = 0.5  # default of the Subtask 1 slider
CLASSIFIER_THRESHOLD = 0.3  # default of the Subtask 2 slider: the shared-task baseline threshold (one for all 25 techniques)
MAX_TECHNIQUES = 3  # techniques per sentence in the table
MAX_ROWS = 5  # technique rows per sentence card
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

# Real Verkhovna Rada excerpts from the final (adjudicated) gold test set: context + one annotated sentence.
# Built by make_examples.py from data/parlamint/annotated/final_gold_150.csv.
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
GOLD = {e["sentence"].strip(): e["gold"] for e in EXAMPLES}


def split_sentences(text):
    # shortcut: regex split on . ! ? … before a capital letter or quote; abbreviations like "т. зв." may split wrongly
    parts = re.split(r'(?<=[.!?…])\s+(?=[«"„(\-–A-ZА-ЯІЇЄҐ0-9])', text.strip())
    return [p.strip() for p in parts if p.strip()]


# sentences shown around a gold sentence in the examples; the annotators did not label them
CONTEXT = {c for e in EXAMPLES for c in split_sentences(e["text"])} - set(GOLD)


@lru_cache(maxsize=None)
def load(repo, multi_label=False):
    kwargs = {"function_to_apply": "sigmoid"} if multi_label else {}
    return pipeline("text-classification", model=repo, top_k=None, device=DEVICE, **kwargs)


def persuasive_prob(scores):
    """P(persuasive) whatever the label names are: 'persuasive' / 'persuasion' (id2label set) or 'LABEL_1' (default)."""
    for s in scores:
        if s["label"].lower() in ("persuasive", "persuasion", "label_1", "1"):
            return s["score"]
    raise ValueError(f"no persuasive label in {scores}")


if ON_ZEROGPU:  # load at startup: downloading inside a @spaces.GPU call would use up its time limit
    for d in DETECTORS:
        if d["repo"]:
            load(d["repo"])
    for c in CLASSIFIERS:
        if c["repo"]:
            load(c["repo"], multi_label=True)


def analyze(text):
    sents = split_sentences(text or "")
    probs = {}
    for d in DETECTORS:
        if d["repo"] and sents:
            out = load(d["repo"])(sents, truncation=True, max_length=MAX_LEN)
            probs[d["name"]] = [persuasive_prob(o) for o in out]
    scores = {}  # classifier name -> per sentence: {technique: probability} for all 25
    for c in CLASSIFIERS:
        if c["repo"] and sents:
            out = load(c["repo"], multi_label=True)(sents, truncation=True, max_length=MAX_LEN)
            scores[c["name"]] = [{s["label"]: s["score"] for s in o} for o in out]
    # all 25 scores are kept, so the classification threshold can change without re-running the models
    return {"sentences": sents, "probs": probs, "scores": scores}


def top_techniques(sc, threshold, k=MAX_TECHNIQUES):
    """(technique, P) pairs with P >= threshold, most likely first."""
    return sorted([(t, p) for t, p in sc.items() if p >= threshold], key=lambda x: -x[1])[:k]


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


SIZE = {d["name"]: d["size"] for d in DETECTORS}
SIZE_CLF = {c["name"]: c["size"] for c in CLASSIFIERS}
LABELS = [t for ts in GROUPS.values() for t in ts]


def badge(name):
    letter, color = SOURCES.get(name, ("?", INK))
    return (f'<span title="{escape(short(name))}" style="display:inline-block;min-width:12px;text-align:center;background:{color};'
            f'color:#fff;font-family:{PIXEL};font-size:9px;padding:4px 5px;border:2px solid {INK};margin-right:8px;'
            f'vertical-align:middle">{letter}</span>')


def label(name, size=None):
    """Badge + training source (+ model size)."""
    return f'{badge(name)}<span style="vertical-align:middle">{escape(short(name))}{f" · {size}" if size else ""}</span>'


def pred_chip(t, p, shared, hit):
    """A predicted technique: filled when another classifier predicts it too, outlined otherwise; check mark = matches human gold."""
    color = GROUP_COLOR.get(GROUP_OF.get(t), INK)
    fill, text = (color, "#fff") if shared else (f"{color}1a", color)
    return (f'<span title="{"another classifier agrees" if shared else "this classifier only"}" style="display:inline-block;'
            f'padding:2px 8px;margin:2px 6px 2px 0;font-size:12px;font-weight:700;background:{fill};color:{text};'
            f'border:2px solid {color}">{"&#10003; " if hit else ""}{escape(t.replace("_", " "))} P={p:.2f}</span>')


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
            f'{label(name, SIZE.get(name))}</div><div style="font-size:14px;line-height:1.9">{" ".join(parts)}</div></div>')


def box(inner, pad="12px 14px", bg=PAPER):
    return (f'<div style="background:{bg};border:2px solid {INK};box-shadow:4px 4px 0 {INK};padding:{pad};'
            f'margin:0 4px 14px 0;color:{INK}">{inner}</div>')


def section(title):
    return (f'<div style="font-family:{PIXEL};font-size:11px;color:{CLAY};margin:22px 0 10px">'
            f'&#9612; {escape(title)}</div>')


NONE = '<span style="opacity:.6;font-size:12px">none</span>'


def sub(title, caption, inner):
    """A titled part of a sentence card."""
    return (f'<div style="margin-top:14px;padding-top:10px;border-top:2px dashed {INK}33">'
            f'<div><span style="font-family:{PIXEL};font-size:10px;color:{CLAY}">{title}</span>'
            f'<span style="font-size:11px;opacity:.7;margin-left:10px">{caption}</span></div>{inner}</div>')


def mini_bar(p, color, threshold, cells=10):
    """Small pixel bar in the technique's group colour; faded below the classification threshold (ink divider)."""
    filled, cut = round(p * cells), round(threshold * cells)
    fill = color if p >= threshold else f"{color}55"
    out = []
    for i in range(cells):
        if i == cut:
            out.append(f'<span style="display:inline-block;width:2px;height:14px;background:{INK};margin:0 2px;vertical-align:middle"></span>')
        out.append(f'<span style="display:inline-block;width:8px;height:11px;margin-right:2px;vertical-align:middle;'
                   f'background:{fill if i < filled else "#e6dfd2"}"></span>')
    return f'<span style="white-space:nowrap">{"".join(out)}</span>'


def detection_part(i, state, threshold):
    rows = ""
    for name, p in state["probs"].items():
        x = p[i]
        verdict, color = ("PERSUASIVE", AMBER_TEXT) if x >= threshold else ("NEUTRAL", BLUE)
        rows += (f'<div style="display:flex;align-items:center;gap:12px;margin-top:8px;flex-wrap:wrap">'
                 f'<span style="width:300px;white-space:nowrap;font-size:12px">{label(name, SIZE.get(name))}</span>{bar(x, threshold)}'
                 f'<span style="font-size:12px;font-weight:700;color:{color}">P={x:.2f} {verdict}</span></div>')
    caption = (f"Subtask 1 &middot; does the sentence contain any persuasion technique? "
               f"P(persuasive) per model; PERSUASIVE when P &ge; the detection threshold {threshold:.2f}")
    return sub("DETECTION", caption, rows or '<div style="font-size:12px;opacity:.6;margin-top:6px">No detector attached.</div>')


def classification_part(i, state, threshold, gold):
    scores = state.get("scores") or {}
    names = [c["name"] for c in CLASSIFIERS if c["name"] in scores]
    caption = (f"Subtask 2 &middot; which of the 25 techniques? P per technique and classifier; predicted when "
               f"P &ge; the classification threshold {threshold:.2f}")
    if not names:
        return sub("CLASSIFICATION &middot; PREDICTED TECHNIQUES", caption,
                   '<div style="font-size:12px;opacity:.6;margin-top:6px">No classifier attached.</div>')
    peak = {t: max(scores[n][i].get(t, 0) for n in names) for t in LABELS}
    ranked = sorted(LABELS, key=lambda t: -peak[t])  # all 25, most likely first
    n_above = sum(peak[t] >= threshold for t in LABELS)

    def row(t):
        color = GROUP_COLOR.get(GROUP_OF.get(t), INK)
        cells = ""
        for n in names:
            p = scores[n][i].get(t, 0)
            cells += (f'<span style="width:190px;white-space:nowrap;font-size:12px">{mini_bar(p, color, threshold)} '
                      f'<span style="font-weight:{700 if p >= threshold else 400};opacity:{1 if p >= threshold else .55}">'
                      f'{p:.2f}</span></span>')
        return (f'<div style="display:flex;gap:12px;align-items:center;margin-top:5px">'
                f'<span style="width:250px;font-size:12px;font-weight:700;color:{color};opacity:{1 if peak[t] >= threshold else .6}">'
                f'<span style="display:inline-block;width:10px;height:10px;background:{color};margin-right:6px"></span>'
                f'{"&#10003; " if t in (gold or []) else ""}{escape(t.replace("_", " "))}</span>{cells}</div>')

    inner = ('<div style="display:flex;gap:12px;font-size:11px;font-weight:700;margin:8px 0 4px">'
             '<span style="width:250px">TECHNIQUE (group colour)</span>'
             + "".join(f'<span style="width:190px">{label(n, SIZE_CLF.get(n))}</span>' for n in names)
             + "</div>")
    first = ranked[:min(max(n_above, 0), MAX_ROWS)]  # visible: up to MAX_ROWS techniques above the threshold
    if not first:
        inner += (f'<div style="font-size:12px;opacity:.7;margin-top:6px">No technique reaches P &ge; {threshold:.2f} '
                  f'for any classifier.</div>')
    inner += "".join(row(t) for t in first)
    rest = ranked[len(first):]
    more_above = n_above - len(first)
    summary = (f"&#9660; show all 25 scores (+{len(rest)} more"
               + (f", {more_above} of them above the threshold" if more_above else "") + ")")
    inner += (f'<details style="margin-top:6px"><summary style="cursor:pointer;font-size:11px;font-weight:700;'
              f'color:{CLAY};list-style:none">{summary}</summary>{"".join(row(t) for t in rest)}</details>')
    # the same predictions as a short list, to read against the HUMAN GOLD block below
    preds = {n: top_techniques(scores[n][i], threshold, k=None) for n in names}  # all above the threshold
    inner += (f'<div style="font-size:11px;font-weight:700;margin-top:12px">PREDICTED LIST (all with '
              f'P &ge; {threshold:.2f}; filled = another classifier agrees, &#10003; = in the human gold)</div>')
    for n in names:
        others = {t for m in names if m != n for t, _ in preds[m]}
        chips = "".join(pred_chip(t, p, t in others, t in (gold or [])) for t, p in preds[n])
        inner += (f'<div style="display:flex;align-items:center;gap:12px;margin-top:6px;flex-wrap:wrap">'
                  f'<span style="width:270px;white-space:nowrap;font-size:12px">{label(n, SIZE_CLF.get(n))}</span>'
                  f'<span>{chips or NONE}</span></div>')
    return sub("CLASSIFICATION &middot; PREDICTED TECHNIQUES", caption, inner)


def gold_part(gold, is_context):
    """Human labels, in their own block so they are not mistaken for predictions."""
    if gold is None:
        why = ("a context sentence: in the gold set only the target sentence of each example was labelled"
               if is_context else "this text is not from the gold set")
        body = f'<b>NOT ANNOTATED</b> &middot; {why}, so there are no human labels to compare with.'
        bg, border = "#eeeae3", "#8a8378"
    elif not gold:
        body = ('<b>NO TECHNIQUE</b> &middot; human annotators labelled this sentence and found no persuasion '
                'technique in it.')
        bg, border = "#e3f5f1", "#12a594"
    else:
        body = technique_chips(gold)
        bg, border = "#e3f5f1", "#12a594"
    return (f'<div style="margin-top:14px;background:{bg};border:2px solid {border};padding:8px 10px;font-size:12px">'
            f'<div style="font-family:{PIXEL};font-size:9px;color:{border};margin-bottom:6px">HUMAN GOLD</div>{body}</div>')


def card(i, sentence, state, det_thr, clf_thr):
    gold = GOLD.get(sentence)
    head_ = (f'<div style="font-size:14px;line-height:1.6"><span style="font-family:{PIXEL};font-size:9px;'
             f'color:{CLAY};margin-right:8px">#{i + 1}</span>{escape(sentence)}</div>')
    return box(head_ + detection_part(i, state, det_thr) + classification_part(i, state, clf_thr, gold) + gold_part(gold, sentence in CONTEXT))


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
            f'padding:10px 12px;color:{INK}"><div style="font-size:11px;font-weight:700">{label(name, SIZE.get(name))}</div>{body}</div>')


def render(state, det_thr, clf_thr):
    sents, probs, scores = state["sentences"], state["probs"], state.get("scores") or {}
    if not sents:
        return box(f'<span style="font-family:{PIXEL};font-size:10px">&gt; READY_</span><br><br>'
                   f'<span style="font-size:13px">Paste a speech excerpt or pick an example, then press ANALYZE.</span>'), None

    tiles = "".join(tile(d["name"], probs.get(d["name"]), det_thr, d["repo"]) for d in DETECTORS)
    legend = (f"Badges A / B / C = training source of the model. P = a model's probability. DETECTION bars: pixels past "
              f"the black divider (detection threshold {det_thr:.2f}) turn yellow &rarr; amber &rarr; red. "
              f"CLASSIFICATION bars: group colour, faded below the divider (classification threshold {clf_thr:.2f}); "
              f"&#10003; = matches the human gold. Hover highlighted text to see P.")
    if not scores:
        legend += " Technique classification (Subtask 2): not attached yet."
    html = (f'<div style="color:{INK}">'
            f'<div style="display:flex;gap:14px;flex-wrap:wrap;margin:4px 4px 10px 0">{tiles}</div>'
            f'<div style="font-size:11px;opacity:.7;margin-bottom:4px">{legend}</div>'
            + section("ANNOTATED TEXT") + box("".join(annotated(n, p, sents, det_thr) for n, p in probs.items())
                                              or '<span style="opacity:.6">No model attached.</span>')
            + section("SENTENCE DETAILS") + "".join(card(i, s, state, det_thr, clf_thr) for i, s in enumerate(sents))
            + "</div>")

    table = pd.DataFrame({"#": range(1, len(sents) + 1), "Sentence": sents})
    gold = [GOLD.get(s) for s in sents]
    table["Human gold"] = ["not annotated" if g is None else ("no technique" if not g else ", ".join(g)) for g in gold]
    for name, p in probs.items():
        table[f"P(persuasive) ({SOURCES.get(name, ('?',))[0]})"] = [round(x, 2) for x in p]
    for name, v in scores.items():
        letter = SOURCES.get(name, ("?",))[0]
        table[f"Top techniques ({letter})"] = [", ".join(f"{t} ({p:.2f})" for t, p in top_techniques(sc, clf_thr)) for sc in v]
    for name, v in scores.items():
        letter = SOURCES.get(name, ("?",))[0]
        for g, ts in GROUPS.items():
            table[f"{g} ({letter})"] = [round(max(sc.get(t, 0) for t in ts), 2) for sc in v]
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
                examples_per_page=len(EXAMPLES),  # all on one page
                example_labels=[f"{e['date']} · {e['gold'][0].replace('_', ' ') + (' +' + str(len(e['gold']) - 1) if len(e['gold']) > 1 else '') if e['gold'] else 'neutral'}"
                                for e in EXAMPLES])
    with gr.Row(equal_height=True):
        button = gr.Button("Analyze", variant="primary", scale=1)
        det_thr = gr.Slider(0.05, 0.95, value=DETECTION_THRESHOLD, step=0.05, scale=2,
                            label="Detection threshold (Subtask 1): PERSUASIVE when P(persuasive) ≥ this")
        clf_thr = gr.Slider(0.05, 0.95, value=CLASSIFIER_THRESHOLD, step=0.05, scale=2,
                            label="Classification threshold (Subtask 2): technique predicted when P ≥ this")

    empty = {"sentences": [], "probs": {}, "scores": {}}
    result = gr.HTML(render(empty, DETECTION_THRESHOLD, CLASSIFIER_THRESHOLD)[0], elem_classes="plain")
    with gr.Accordion("Scores as a table", open=False):
        table = gr.Dataframe(wrap=True)
    gr.Markdown(
        "*Models: XLM-RoBERTa fine-tuned on 2,236 sentences per training source. Scores are per sentence; "
        "context is not used. 'Human gold' is shown only for the annotated sentence of a built-in example "
        "(the final adjudicated gold labels).*")

    state = gr.State(empty)

    @gpu  # on the event handler itself: ZeroGPU only detects decorated functions that Gradio events call directly
    def analyze_and_render(text, det, clf):
        new_state = analyze(text)
        return (new_state, *render(new_state, det, clf))

    # one step, so the results show a spinner while the models run
    button.click(analyze_and_render, [text, det_thr, clf_thr], [state, result, table])
    text.submit(analyze_and_render, [text, det_thr, clf_thr], [state, result, table])
    for slider in (det_thr, clf_thr):  # re-threshold without re-running the models
        slider.change(render, [state, det_thr, clf_thr], [result, table])

if __name__ == "__main__":
    demo.launch(**(STYLE if GRADIO_6 else {}))
