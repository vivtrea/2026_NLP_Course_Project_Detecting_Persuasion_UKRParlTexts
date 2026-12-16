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

A free account can host Gradio Spaces only on **ZeroGPU** hardware (up to 2 of them); CPU Spaces now need a PRO subscription.

1. On huggingface.co, go to New → Space. Choose SDK **Gradio** and hardware **ZeroGPU**.
2. Upload the files in this folder: `app.py`, `requirements.txt`, `examples.json` and this `README.md` (its header configures the Space), for example with `huggingface_hub.upload_folder(repo_id="<user>/<space>", repo_type="space", folder_path="demo", ignore_patterns=["__pycache__/*"])`.

On ZeroGPU, `app.py` loads the models when the Space starts and runs them inside a `@spaces.GPU` function. A GPU is attached only for that call. Locally the `spaces` package is not installed, so the app runs on CPU. Free accounts have a daily ZeroGPU quota. One analysis takes a few seconds of it.

## Examples

`examples.json` holds 12 real excerpts from the ParlaMint-UA gold test set: 9 persuasive and 3 neutral, covering 13 of the 25 techniques. Each one is the annotated sentence plus the context shown before it. `gold` holds the final adjudicated labels from `data/parlamint/annotated/final_gold_150.csv`. Rebuild the file with `python demo/make_examples.py`, which uses the app's own sentence splitter, so each gold sentence is found again exactly. The app shows these labels as "Human gold" next to the predictions. Because these sentences are part of the test set, the demo shows them for illustration only and is not an evaluation.
