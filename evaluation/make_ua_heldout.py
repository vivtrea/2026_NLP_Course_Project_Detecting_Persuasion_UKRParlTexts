"""Rebuild the 345 held-out UA sentences that the C models (irenkadj/...) used for epoch choice and thresholds.

It repeats the --final split of detection/detection_ua_corpus.py and classification/classification_ua_corpus.py
(StratifiedGroupKFold(5, shuffle=True, random_state=42), first fold = held-out, split by document).
Needs scikit-learn 1.8: versions 1.5-1.7 shuffle differently and give 1433 / 339 instead of 1427 / 345.

Input: the private ua_persuasion_sentences.jsonl. Output: ua_heldout_345.csv (doc, text, label, techniques).
Both stay outside the repo: never commit them.

Run: python evaluation/make_ua_heldout.py [path/to/ua_persuasion_sentences.jsonl] [output.csv]
"""
import sys
from pathlib import Path

import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "classification"), str(ROOT / "detection")]
import classification_ua_corpus as uc  # noqa: E402  same data cleanup as training
import detection_ua_corpus  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "ua_persuasion_sentences.jsonl").resolve()
dst = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT.parent / "ua_heldout_345.csv")
assert sklearn.__version__.startswith("1.8"), f"needs scikit-learn 1.8 (the split changed between versions), got {sklearn.__version__}"
detection_ua_corpus.DATA_FILE = uc.DATA_FILE = src

det, clf = detection_ua_corpus.load_data(), uc.load_ua()
assert det.text.tolist() == clf.text.tolist() and (det.label.values == clf.label.values).all()
splits = [next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=uc.SEED).split(d, d.label, d.doc)) for d in (det, clf)]
assert (splits[0][1] == splits[1][1]).all()  # the detector and the classifier held out the same rows
train_idx, val_idx = splits[1]
assert (len(train_idx), len(val_idx)) == (1427, 345), "does not match n_train / n_val in the models' training_config.json"

val = clf.iloc[val_idx]
val.assign(techniques=val.techs.map(sorted))[["doc", "text", "label", "techniques"]].to_csv(dst, index=False, encoding="utf-8")
print(f"{len(val)} sentences, {val.label.sum()} persuasive, docs {sorted(val.doc.unique())} -> {dst}")
