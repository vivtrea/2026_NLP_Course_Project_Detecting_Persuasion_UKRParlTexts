<p align="center">
  <a href="https://huggingface.co/spaces/vivtrea/persuasion-detection-uk"><img src="assets/readme_banner.svg" alt="Persuasion detector: persuasion techniques in Ukrainian parliamentary speech" width="100%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/vivtrea/persuasion-detection-uk"><img src="https://img.shields.io/badge/demo-Hugging%20Face%20Space-d97757?style=flat-square&labelColor=1f1d1a" alt="Demo on Hugging Face Spaces"></a>
  <a href="https://huggingface.co/datasets/vivtrea/parlamint-ua-persuasion"><img src="https://img.shields.io/badge/dataset-ParlaMint--UA%20persuasion-0e7490?style=flat-square&labelColor=1f1d1a" alt="Dataset on the Hugging Face Hub"></a>
  <a href="#models-on-the-hugging-face-hub"><img src="https://img.shields.io/badge/models-6%20on%20the%20Hub-4f6fd0?style=flat-square&labelColor=1f1d1a" alt="Models on the Hugging Face Hub"></a>
  <a href="#results"><img src="https://img.shields.io/badge/task-SlavicNLP%202025%2C%20Subtasks%201%20and%202-b45309?style=flat-square&labelColor=1f1d1a" alt="SlavicNLP 2025 Shared Task, Subtasks 1 and 2"></a>
  <img src="https://img.shields.io/badge/UCU-NLP%202026-8e4ec6?style=flat-square&labelColor=1f1d1a" alt="UCU NLP 2026">
</p>

# Detecting and Classifying Persuasion Techniques in Ukrainian Parliamentary Texts

UCU NLP course project, 2026. We adapt the SlavicNLP 2025 Shared Task on persuasion techniques to Ukrainian, a language
the shared task did not cover. Every sentence of a Verkhovna Rada speech gets two predictions:

- **Subtask 1, detection:** does the sentence contain any persuasion technique? (binary, F1)
- **Subtask 2, classification:** which of the 25 techniques does it contain? (multi-label, the set can be empty; micro and macro F1)

There was no annotated Ukrainian data, so we built three training sources and fine-tuned XLM-RoBERTa on each:

| | Source | Training data | How it was labelled |
|---|---|---|---|
| ![A](https://img.shields.io/badge/-A-d97757?style=flat-square) | Translated Polish | Polish parliamentary sentences, machine-translated to Ukrainian | human labels from the Polish corpus |
| ![B](https://img.shields.io/badge/-B-0e7490?style=flat-square) | ParlaMint-UA, LLM labels | ParlaMint-UA sentences (real Verkhovna Rada speech) | labelled by an LLM (Lapa) |
| ![C](https://img.shields.io/badge/-C-7c3aed?style=flat-square) | UA persuasion corpus | Ukrainian parliamentary sentences | human labels (private data) |

## Try the demo

<table>
  <tr>
    <td width="200" align="center">
      <a href="https://huggingface.co/spaces/vivtrea/persuasion-detection-uk"><img src="assets/qrcode_demo.png" width="180" alt="QR code linking to the demo"></a>
    </td>
    <td>
      <b><a href="https://huggingface.co/spaces/vivtrea/persuasion-detection-uk">huggingface.co/spaces/vivtrea/persuasion-detection-uk</a></b>
      <br><br>
      Paste an excerpt from a Verkhovna Rada speech, or pick one of 12 real excerpts from our gold test set.
      The app splits it into sentences and runs all 6 models: for every sentence, the detectors A, B and C give
      the probability that it is persuasive, and the classifiers name the most likely techniques next to the human labels.
      Two sliders move the detection and classification thresholds without running the models again.
      <br><br>
      Runs on a free ZeroGPU Space: if it has been idle, it may take a while to start.
    </td>
  </tr>
</table>

## Dataset

<table>
  <tr>
    <td width="200" align="center">
      <a href="https://huggingface.co/datasets/vivtrea/parlamint-ua-persuasion"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-lg.svg" alt="Dataset on the Hugging Face Hub"></a>
      <br><br>
      <img src="https://img.shields.io/badge/license-CC%20BY%204.0-1f1d1a?style=flat-square" alt="CC BY 4.0">
    </td>
    <td>
      <b><a href="https://huggingface.co/datasets/vivtrea/parlamint-ua-persuasion">huggingface.co/datasets/vivtrea/parlamint-ua-persuasion</a></b>
      <br><br>
      Sentences from Verkhovna Rada speeches (ParlaMint-UA 4.0, 2012-2023) labelled with the 25 persuasion techniques.
      The LLM-labelled part is the training data of source B; the human gold part is our test set <code>parlamint_gold</code>.
      No sitting appears in both parts.
    </td>
  </tr>
</table>

| Config | Split | Sentences | Persuasive | Labels |
|---|---|---|---|---|
| `llm_annotated` | `train` | 2,995 | 42% | Lapa LLM, prompt `lapa-v2` (not checked by people) |
| `gold` | `test` | 150 | 30% | two independent annotators, disagreements resolved by a third |

```python
from datasets import load_dataset

train = load_dataset("vivtrea/parlamint-ua-persuasion", "llm_annotated", split="train")
test = load_dataset("vivtrea/parlamint-ua-persuasion", "gold", split="test")
```

## Authors

<table>
  <tr>
    <td align="center"><b>Roman Pempus</b></td>
    <td align="center"><b>Iryna Svyrydenko</b></td>
    <td align="center"><b>Andrii Hovorov</b></td>
  </tr>
</table>

## Results

Three test sets: the 460-sentence Polish test set translated to Ukrainian (`pl_test`), 150 ParlaMint-UA sentences labelled by two
annotators with disagreements resolved by a third (`parlamint_gold`, [on the Hub](https://huggingface.co/datasets/vivtrea/parlamint-ua-persuasion)), and 345 held-out sentences of the UA corpus (`ua_heldout`).
Produced by `evaluation/evaluate_demo_models.ipynb`; all numbers are in `evaluation/outputs/`.

Detection, F1 of the positive class at threshold 0.5:

| Model | pl_test | parlamint_gold | ua_heldout |
|---|---|---|---|
| A: translated Polish, XLM-R large | **0.807** | 0.567 | 0.573 |
| B: ParlaMint-UA LLM labels, XLM-R base | 0.729 | **0.584** | 0.491 |
| C: UA corpus, XLM-R large | 0.735 | 0.525 | **0.591** |

Classification, micro F1 / macro F1 at threshold 0.3 (macro over the techniques that occur in that test set):

| Model | pl_test | parlamint_gold | ua_heldout |
|---|---|---|---|
| A: translated Polish, XLM-R large | **0.258 / 0.200** | **0.189 / 0.156** | **0.146 / 0.127** |
| B: ParlaMint-UA LLM labels, XLM-R base | 0.064 / 0.043 | 0.046 / 0.054 | 0.054 / 0.028 |
| C: UA corpus, XLM-R base | 0.126 / 0.071 | 0.094 / 0.080 | 0.108 / 0.071 |

Notes:

- The C models chose their best epoch (and the C classifier its per-technique thresholds) on `ua_heldout`, so C is slightly optimistic there.
- Agreement between the two human annotators on `parlamint_gold` is moderate: Cohen's $\kappa = 0.43$ for detection, micro F1 $0.48$ between annotators on techniques (`data_understanding/annotator_agreement.ipynb`). Model scores on this set should be read against that ceiling.
- For reference, the shared task reports detection F1 of about $0.90$ and classification micro / macro F1 of $0.24 / 0.10$ (baseline) for Polish. Those are paragraph-level scores on original Polish text, so they are not directly comparable with our sentence-level scores on Ukrainian.
- Translation quality (COMET-Kiwi, first 100 training rows, mean): DeepL $0.855$, TranslateGemma $0.842$, Lapa (4-bit) $0.831$, Opus-MT $0.729$. Lapa was used for the full data set.

## Repository structure

One folder per pipeline stage, in the order they are run:

```
data/                       all data (see Data below)
translation/                Polish to Ukrainian translation: Lapa, DeepL, Opus-MT, TranslateGemma
translation_evaluation/     COMET-Kiwi scores and the manual (blind A/B) evaluation
parlamint/                  ParlaMint-UA sample and its LLM annotation
data_understanding/         EDA notebooks, annotator agreement, figures/ for the slides
detection/                  Subtask 1 training (notebooks per training source, script for the UA corpus)
classification/             Subtask 2 training (same layout as detection/)
evaluation/                 all final models on all three test sets
demo/                       Gradio app, deployed as a Hugging Face Space
deprecated/                 early experiments, kept for the record (see deprecated/README.md)
assets/                     images for this README
```

File names follow `<task>_<training source>_<detail>`, for example `detection_pl_translated_2236.ipynb` (detection,
trained on translated Polish, 2,236 training rows) or `classification_ua_corpus.py`.

## Data

| Path | Content | Source |
|---|---|---|
| `data/original/pl_train.csv` | 2,809 Polish sentences with 25-technique labels (1,496 persuasive) | `data/PL/train.csv` of [SlavicNLP/SlavicPersuasionTechniques](https://github.com/SlavicNLP/SlavicPersuasionTechniques) |
| `data/translated/pl_train_translated_lapa.csv` | the same rows translated to Ukrainian (`content_uk`): **training data of source A** | `translation/translation_lapa.ipynb` |
| `data/translated/pl_test_translated_lapa.csv` | 460 Polish test sentences (222 persuasive), translated: **test set `pl_test`** | `translation/translation_lapa.ipynb` |
| `data/translated/pl_train_first100_translated_<system>.csv` | first 100 training rows translated by lapa, deepl, opus, translategemma | `translation/` |
| `data/manual_eval/` | blind A/B sheet (Lapa vs DeepL, 30 sentences) and its key | `translation_evaluation/manual_evaluation.ipynb` |
| `data/parlamint/parlamint_ua_sample.csv` | 3,400 ParlaMint-UA sentences, split into `llm_train` (3,000), `human_train` (250), `gold_test` (150) | `parlamint/prepare_parlamint.py`, from [ParlaMint-UA 4.0](http://hdl.handle.net/11356/1859) (CC BY 4.0) |
| `data/parlamint/parlamint_ua_<split>.csv` | the three splits as separate files, with empty label columns for annotation | `parlamint/prepare_parlamint.py` |
| `data/parlamint/llm/lapa-v2-vllm_*` | LLM (Lapa, prompt `lapa-v2`) labels and raw answers for ParlaMint and for a Polish dev set: **training data of source B** | `parlamint/annotate_lapa_vllm.ipynb` |
| `data/parlamint/annotated/gold_andrii.csv`, `gold_iryna.csv` | the 150 `gold_test` sentences labelled independently by two annotators | Label Studio |
| `data/parlamint/annotated/gold_disagreements.csv`, `gold_final_150.csv` | the disagreements and the final labels after a third annotator resolved them: **test set `parlamint_gold`** | `data_understanding/annotator_agreement.ipynb` |

The UA persuasion corpus (`ua_persuasion_sentences.jsonl`, 2,236 lines, 1,772 sentences after removing speaker tags and duplicates; training data of source C) is private and
not in the repository. Keep it next to the repository folder (or pass `--data PATH`); `.gitignore` blocks it from being
committed. `evaluation/make_ua_heldout.py` rebuilds the 345-sentence test set `ua_heldout` from it.

Label strings use the shared-task names with underscores, for example `Loaded_Language`, `Doubt` (Casting Doubt),
`Name_Calling-Labeling`. Columns `techniques` / `labels` hold stringified Python lists; read them with `ast.literal_eval`.

## Setup

```bash
git clone https://github.com/vivtrea/2026_NLP_Course_Project_Detecting_Persuasion_UKRParlTexts.git
cd 2026_NLP_Course_Project_Detecting_Persuasion_UKRParlTexts
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training and LLM steps need a CUDA GPU. We ran them on Kaggle (T4), Google Colab (T4) and vast.ai; each notebook says
where it was run in its first cell. Notebooks clone this repository themselves when they run on Kaggle or Colab, so
uploading the `.ipynb` file is enough.

Secrets, never written into the code:

- `HF_TOKEN`: Hugging Face read token, for the gated models (TranslateGemma, COMET-Kiwi). On Kaggle and Colab add it as a secret.
- `HF_TOKEN_WRITE`: write token, only to upload trained models (cells with `UPLOAD = True`).
- `DEEPL_API_KEY`: in a `.env` file in the repository root (gitignored), only for `translation/translation_deepl.ipynb`.

## How to run

The committed data already contains the output of every step, so each step can be run on its own.

1. **Translation** (`translation/`)
   - `translation_lapa.ipynb` (Colab, T4): Lapa (`lapa-llm/lapa-v0.1.3-instruct`, 4-bit), full train and test sets. Upload the Polish test file (`test-2.csv`) from the source repository when asked.
   - `translation_deepl.ipynb` (local, `DEEPL_API_KEY`), `translation_opus.py` (local, CPU: `python translation/translation_opus.py`), `translation_translategemma.ipynb` (Kaggle, `HF_TOKEN`): the first 100 training rows, for comparison.
2. **Translation evaluation** (`translation_evaluation/`)
   - `comet_kiwi_first100.ipynb` (Kaggle or Colab, `HF_TOKEN`): reference-free COMET-Kiwi for the 4 systems, writes `comet_kiwi_first100_scores.csv`.
   - `manual_evaluation.ipynb` (local): automatic sanity checks, the blind A/B sheet and its analysis. `persuasion_comparison.md`: 20 technique-heavy sentences side by side.
3. **ParlaMint-UA** (`parlamint/`)
   - `python parlamint/prepare_parlamint.py` (local): downloads ParlaMint-UA 4.0 into `data/parlamint/raw/` (gitignored), cleans and samples it.
   - `annotate_lapa_vllm.ipynb` (vast.ai, one GPU with 40 GB or more): labels the sample with Lapa through vLLM, using the prompt and parsing of `annotate_lapa.py` (which also runs alone on Colab, 4-bit).
4. **Data understanding** (`data_understanding/`, local): `eda_pl_translated.ipynb`, `eda_parlamint.ipynb`, `eda_llm_annotation.ipynb` (LLM labels vs experts), `annotator_agreement.ipynb` (Cohen's $\kappa$, builds `gold_disagreements.csv`).
5. **Detection** (`detection/`)
   - `detection_pl_translated_2236.ipynb`, `detection_parlamint_llm_2236.ipynb` (Kaggle, T4): XLM-R base and large on 2,236 training rows per source, tested on `pl_test`. Large runs in fp32 (fp16 collapsed to one class). Earlier result files are in `detection/outputs/`.
   - `python detection/detection_ua_corpus.py --model xlm-roberta-large [--final] [--data PATH]` (CUDA GPU): 5-fold cross-validation on the UA corpus split by document; `--final` trains the released model.
6. **Classification** (`classification/`): the same layout. Weighted BCE (positive weight per technique), sigmoid outputs, threshold 0.3 and per-technique thresholds tuned on validation. `python classification/classification_ua_corpus.py --model xlm-roberta-base [--final] [--data PATH]`.
7. **Evaluation** (`evaluation/`)
   - `python evaluation/make_ua_heldout.py` (needs scikit-learn 1.8): rebuilds `ua_heldout_345.csv` next to the repository.
   - `evaluate_demo_models.ipynb` (Kaggle, T4, Internet on, about 10 minutes): attach `ua_heldout_345.csv` as a private Kaggle dataset and run all cells. It downloads the 6 models from the Hub, scores them on the 3 test sets and checks itself against the numbers from training (detection F1 0.807 and classification 0.258 / 0.200 for model A on `pl_test`; the C classifier's validation scores on `ua_heldout`).
8. **Demo** (`demo/`): `pip install -r demo/requirements.txt && python demo/app.py`, then open http://127.0.0.1:7860. See `demo/README.md` for the Space.

## Models on the Hugging Face Hub

| Source | Detection (Subtask 1) | Classification (Subtask 2) |
|---|---|---|
| A: translated Polish | [vivtrea/xlmr-large-uk-persuasion-detection-pl-translated](https://huggingface.co/vivtrea/xlmr-large-uk-persuasion-detection-pl-translated) | [vivtrea/xlmr-large-uk-persuasion-techniques-pl-translated](https://huggingface.co/vivtrea/xlmr-large-uk-persuasion-techniques-pl-translated) |
| B: ParlaMint-UA, LLM labels | [vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm](https://huggingface.co/vivtrea/xlmr-base-uk-persuasion-detection-parlamint-llm) | [r0mario/xlmr-base-uk-persuasion-techniques-parlamint-llm](https://huggingface.co/r0mario/xlmr-base-uk-persuasion-techniques-parlamint-llm) |
| C: UA corpus | [irenkadj/xlmr-large-uk-persuasion-detection](https://huggingface.co/irenkadj/xlmr-large-uk-persuasion-detection) | [irenkadj/xlmr-base-uk-persuasion-techniques](https://huggingface.co/irenkadj/xlmr-base-uk-persuasion-techniques) |

The other model size of sources A and B is public as well: `vivtrea/xlmr-base-uk-persuasion-detection-pl-translated`, `vivtrea/xlmr-base-uk-persuasion-techniques-pl-translated`, `vivtrea/xlmr-large-uk-persuasion-detection-parlamint-llm` and `r0mario/xlmr-large-uk-persuasion-techniques-parlamint-llm`.

## Citation

```bibtex
@misc{hovorov_persuasion_ukrparltexts_2026,
  author       = {Andrii Hovorov and Iryna Svyrydenko and Roman Pempus},
  title        = {Detection and Classification of Persuasion Techniques in Ukrainian Parliamentary Debates},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/vivtrea/2026_NLP_Course_Project_Detecting_Persuasion_UKRParlTexts}}
}
```

## References

- ParlaMint-UA persuasion dataset (this project): https://huggingface.co/datasets/vivtrea/parlamint-ua-persuasion
- Piskorski, J., Dimitrov, D. I., Ernst, M., Haneczok, J., Marcinczuk, M., Modzelewski, A., and Yangarber, R. (2026). A Corpus of Persuasion Techniques in Slavic Languages. Proceedings of LREC 2026, 3599-3616. https://doi.org/10.63317/46rmmqosdrgt
- SlavicNLP 2025 Shared Task on the detection and classification of persuasion techniques in parliamentary debates and social media.
- ParlaMint-UA 4.0, Ukrainian parliamentary corpus, CLARIN.SI repository, http://hdl.handle.net/11356/1859
