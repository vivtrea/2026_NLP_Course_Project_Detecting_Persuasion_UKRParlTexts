# Deprecated

Early experiments kept for the record. They are not part of the pipeline, are not maintained, and may read files from the
current working directory or under names that no longer exist (for example `PL_train_first_100_uk.csv`, now
`data/translated/pl_train_first100_translated_lapa.csv`).

| File | What it was | Replaced by |
|---|---|---|
| `LAPA_TestTranslation_NLP.ipynb` | First Colab test of Lapa translation | `translation/translation_lapa.ipynb` |
| `lapa_translation_train.py` | Lapa translation of 100 rows through the `lapa-llm/lapa` HF Space (`gradio_client`) | `translation/translation_lapa.ipynb` |
| `pl.tr.data_detection.ipynb` | First detection run (XLM-R base and large, all 2,809 translated training rows, files in the working directory) | `detection/detection_pl_translated_2236.ipynb` |
| `sm_tr_evaluate.py` | COMET-Kiwi scores for Lapa, DeepL and Opus-MT on 100 rows | `translation_evaluation/comet_kiwi_first100.ipynb` (adds TranslateGemma) |
| `results_comp.py` | Prints the largest Lapa vs Opus-MT COMET gaps from the output of `sm_tr_evaluate.py` | `translation_evaluation/comet_kiwi_first100.ipynb` |
| `pers_comparison.py` | Wrote `translation_evaluation/persuasion_comparison.md` (20 technique-heavy sentences side by side with COMET scores) | the Markdown file is kept as a result |
