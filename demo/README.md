---
title: Persuasion Detection UK
emoji: 🗣️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: false
---

# Demo: persuasion techniques in Ukrainian parliamentary speech

A Gradio app. Paste an excerpt from a Verkhovna Rada speech. The app splits it into sentences, and every attached detection model marks the sentences that contain a persuasion technique. The models' results appear side by side, one column per training source. A slider changes the decision threshold without running the models again. A panel for technique classification (Subtask 2) is reserved and fills in once a classifier is attached.

## Run locally

```bash
pip install -r demo/requirements.txt
python demo/app.py        # opens http://127.0.0.1:7860
```

## Attach a model

1. Upload the trained model to the Hugging Face Hub with `push_to_hub`, from the same Kaggle run that trained it.
2. In `app.py`, put the Hub id (for example `user/xlmr-large-uk-persuasion-detection-parlamint-llm`) into the `repo` field of a slot in `DETECTORS`. A local folder path also works. For a Subtask 2 model, set `CLASSIFIER`.
3. Private repos need a read token in the `HF_TOKEN` environment variable. On a Space, add it as a secret.

The app reads either label name: `persuasive` (if the model config sets `id2label`) or the default `LABEL_1`.

## Deploy as a Hugging Face Space

Create a Gradio Space and upload the three files in this folder: `app.py`, `requirements.txt` and `examples.json`, plus this `README.md`, whose header configures the Space. The free CPU tier is enough. XLM-R large takes about 1–3 s per sentence there, and each model is downloaded once at its first request.

## Examples

`examples.json` holds 5 real excerpts from the ParlaMint-UA gold test set. Each one is the annotated sentence plus the context shown before it. `gold` lists the techniques that **both** annotators (`data/parlamint/annotated/gold_andrii.csv` and `gold_ira.csv`) gave the sentence. The app shows these labels as "Human gold" next to the predictions. Because these sentences are part of the test set, the demo shows them for illustration only and is not an evaluation.
