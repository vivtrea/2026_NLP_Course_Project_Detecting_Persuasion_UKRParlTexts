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

A Gradio app. Paste an excerpt from a Verkhovna Rada speech. The app splits it into sentences and runs 6 models on each one: 3 detectors (Subtask 1: does the sentence contain any persuasion technique?) and 3 classifiers (Subtask 2: which of the 25 techniques?), one of each per training source:

| Badge | Training source | Detector | Classifier |
|---|---|---|---|
| A | translated Polish | `vivtrea/xlmr-large-uk-persuasion-detection-pl-translated` | `vivtrea/xlmr-large-uk-persuasion-techniques-pl-translated` |
| B | ParlaMint-UA, LLM labels | `vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm` | `r0mario/xlmr-base-uk-persuasion-techniques-parlamint-llm` |
| C | UA persuasion corpus | `irenkadj/xlmr-large-uk-persuasion-detection` | `irenkadj/xlmr-base-uk-persuasion-techniques` |

Each sentence gets a card with a DETECTION part (one probability bar per detector), a CLASSIFICATION part (the most likely techniques per classifier, all 25 scores on demand, and the list of predicted techniques) and a HUMAN GOLD block. Two sliders set the detection threshold (default 0.5) and the classification threshold (default 0.3, the shared-task baseline); moving them does not run the models again.

## Run locally

```bash
pip install -r demo/requirements.txt
python demo/app.py        # opens http://127.0.0.1:7860
```

The first run downloads about 10 GB of models into the Hugging Face cache.

## Change a model

Edit the `repo` field of an entry in `DETECTORS` or `CLASSIFIERS` in `app.py` (a Hub id or a local folder). All 6 models are public; a private one needs a read token in the `HF_TOKEN` environment variable (on a Space: a secret). Detectors may name the positive class `persuasive`, `persuasion` or `LABEL_1`; classifiers must use the 25 technique names of the taxonomy as labels.

## Deploy as a Hugging Face Space

A free account can host Gradio Spaces only on **ZeroGPU** hardware (up to 2 of them); CPU Spaces now need a PRO subscription.

1. On huggingface.co, go to New → Space. Choose SDK **Gradio** and hardware **ZeroGPU**.
2. Upload the files in this folder: `app.py`, `requirements.txt`, `examples.json` and this `README.md` (its header configures the Space), for example with `huggingface_hub.upload_folder(repo_id="<user>/<space>", repo_type="space", folder_path="demo", ignore_patterns=["__pycache__/*", "make_examples.py"])`.

On ZeroGPU, `app.py` loads the models when the Space starts and runs them inside a `@spaces.GPU` function. A GPU is attached only for that call. Locally the `spaces` package is not installed, so the app runs on CPU. Free accounts have a daily ZeroGPU quota. One analysis takes a few seconds of it.

## Examples

`examples.json` holds 12 real excerpts from the ParlaMint-UA gold test set: 9 persuasive and 3 neutral, covering 13 of the 25 techniques. Each one is the annotated sentence plus the context shown before it. `gold` holds the final adjudicated labels from `data/parlamint/annotated/gold_final_150.csv`. Rebuild the file with `python demo/make_examples.py`, which uses the app's own sentence splitter, so each gold sentence is found again exactly. The app shows these labels in the HUMAN GOLD block of the annotated sentence; the context sentences were not annotated and are marked as such. Because these sentences are part of the test set, the demo shows them for illustration only and is not an evaluation.
