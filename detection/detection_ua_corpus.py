"""Persuasion detection (binary) trained only on Ukrainian sentences.

Data: ua_persuasion_sentences.jsonl, private and kept outside the repo (default: next to the repo folder;
--data PATH to point elsewhere). Never commit it or results/.
Evaluation: 5-fold cross-validation split by document, so no sitting is in train and test at once.
Model setup follows deprecated/pl.tr.data_detection.ipynb (XLM-R, lr 2e-5, batch 16), but up to 10 epochs with early stopping on val F1.

--notebook: exactly the notebook's hyperparameters (4 epochs, no warmup, max_length 256, no early stopping).
xlm-roberta-large always: fp32, lr 1e-5, 10% warmup, class-weighted loss, early stopping only after val F1 > 0
(without these, large stayed at the class prior, F1=0, in 1-3 of 5 folds).

--final: train ONE model on all documents (~20% of docs held out only to pick the best epoch)
         and save it to results/.../final_model (fp16). Metrics for reporting come from the CV run.
--epochs N: override the number of epochs (default 4 with --notebook, 10 otherwise).

Run: .venv/Scripts/python.exe detection/detection_ua_corpus.py [--model xlm-roberta-large] [--notebook] [--epochs N] [--data PATH]
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT.parent / "ua_persuasion_sentences.jsonl"  # private: outside the repo; --data overrides
SEED = 42
N_FOLDS = 5
MAX_LENGTH = 128  # sentences: median 7 words, max 122 (notebook used 256)
# Speaker tags ("СПІКЕР 11.", "ГОЛОВУЮЧА.") and "_____." separators are transcript markup, not speech.
MARKUP = re.compile(r"^(СПІКЕР \d+|ГОЛОВУЮЧ(ИЙ|А))\.?$|^[\W_]*$")


def load_data() -> pd.DataFrame:
    df = pd.read_json(DATA_FILE, lines=True, encoding="utf-8")
    df["text"] = df["text"].str.strip()
    df = df[~df["text"].str.match(MARKUP)]
    # Same sentence in several places: keep one copy (else it leaks across folds), persuasive if any copy is.
    df = (df.groupby("text", as_index=False, sort=False)
            .agg(doc=("doc", "first"), label=("has_persuasion", "max")))
    return df.reset_index(drop=True)


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, max_length: int):
        self.enc = tokenizer(frame["text"].tolist(), truncation=True, max_length=max_length)
        self.labels = frame["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.labels[i]}


class EarlyStoppingAfterLearning(EarlyStoppingCallback):
    """Patience counts only once val F1 > 0: large sits at F1=0 for 2-7 epochs before it starts to learn."""
    def check_metric_value(self, args, state, control, metric_value):
        if metric_value > 0 or (state.best_metric or 0) > 0:
            super().check_metric_value(args, state, control, metric_value)


def weighted_ce(weight: torch.Tensor):
    """Class-weighted CE (balanced weights): predicting all-0 no longer minimises the loss."""
    def loss(outputs, labels, num_items_in_batch=None):
        ce = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight.to(outputs.logits.device), reduction="sum")
        # Trainer does not divide a custom loss by grad accumulation: normalise by the items in the whole accumulated batch
        return ce / (num_items_in_batch if num_items_in_batch is not None else len(labels))
    return loss


def train_fold(model_name: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame | None, out: Path,
               notebook: bool, epochs: int, save_to: Path | None = None) -> np.ndarray | None:
    max_length = 256 if notebook else MAX_LENGTH
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    large = "large" in model_name
    args = TrainingArguments(
        output_dir=str(out),
        learning_rate=1e-5 if large else 2e-5,  # large: 1.5e-5 gave grad-norm spikes up to 330 and stuck folds
        per_device_train_batch_size=8 if large else 16,
        gradient_accumulation_steps=2 if large else 1,
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,  # notebook: 4; 4 epochs (~290 steps) underfit: F1=0 on val until epoch 4
        warmup_steps=0 if notebook and not large else 0.1,  # float = ratio of total steps (transformers 5); small data: without warmup XLM-R sometimes collapses to one class
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,  # no optimizer state: ~3x less disk writing per epoch
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available() and not large,  # fp16 made large collapse to one class in some folds
        report_to="none",
        seed=SEED,
        logging_strategy="epoch",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TextDataset(train, tokenizer, max_length),
        eval_dataset=TextDataset(val, tokenizer, max_length),
        processing_class=tokenizer,  # also gives dynamic padding
        compute_metrics=lambda p: metrics(p.label_ids, p.predictions.argmax(-1)),
        callbacks=[] if notebook else [(EarlyStoppingAfterLearning if large else EarlyStoppingCallback)(early_stopping_patience=3)],
        compute_loss_func=weighted_ce(torch.tensor(len(train) / (2 * np.bincount(train.label, minlength=2)), dtype=torch.float)) if large else None,
    )
    trainer.train()
    if save_to:  # best epoch (load_best_model_at_end), fp16 halves the size; fine for inference
        trainer.model.half().save_pretrained(save_to)
        tokenizer.save_pretrained(save_to)
        print(f"best val: {trainer.state.best_metric}  saved to {save_to}")
    logits = trainer.predict(TextDataset(test, tokenizer, max_length)).predictions if test is not None else None
    shutil.rmtree(out, ignore_errors=True)  # checkpoints are ~1 GB each; only predictions are kept
    return None if logits is None else logits.argmax(-1)


def main() -> None:
    global DATA_FILE  # --data replaces the default path for load_data / load_ua
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--notebook", action="store_true", help="use the notebook's hyperparameters")
    parser.add_argument("--final", action="store_true", help="train one model on all data and save it")
    parser.add_argument("--epochs", type=int, help="default: 4 with --notebook, 10 otherwise")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="path to ua_persuasion_sentences.jsonl")
    cli = parser.parse_args()
    DATA_FILE = cli.data
    model_name = cli.model
    epochs = cli.epochs or (4 if cli.notebook else 10)
    out_dir = ROOT / "results" / f"detection_ua_corpus_{model_name.split('/')[-1]}{'_notebook' if cli.notebook else ''}{f'_{epochs}ep' if cli.epochs else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data()
    assert not df["text"].str.match(MARKUP).any() and df["text"].is_unique
    print(f"{len(df)} sentences after cleanup, {df.label.sum()} persuasive ({df.label.mean():.0%}), "
          f"{df.doc.nunique()} docs | CUDA: {torch.cuda.is_available()}")

    if cli.final:
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        tr_idx, val_idx = next(inner.split(df, df.label, df.doc))
        train, val = df.iloc[tr_idx], df.iloc[val_idx]
        assert not set(train.doc) & set(val.doc)
        print(f"final model: train {len(train)} / val {len(val)} sentences (val docs: {sorted(val.doc.unique())})")
        train_fold(model_name, train, val, None, out_dir / "final_tmp", cli.notebook, epochs, save_to=out_dir / "final_model")
        (out_dir / "final_model" / "training_config.json").write_text(json.dumps(
            {"model": model_name, "notebook_hparams": cli.notebook, "epochs": epochs, "seed": SEED,
             "max_length": 256 if cli.notebook else MAX_LENGTH, "n_train": len(train), "n_val": len(val)}, indent=2))
        return

    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for k, (_, test_idx) in enumerate(outer.split(df, df.label, df.doc)):
        df.loc[test_idx, "fold"] = k
    for col in ["pred_xlmr", "pred_tfidf"]:
        df[col] = -1

    rows = []
    for k in range(N_FOLDS):
        test = df[df.fold == k]
        rest = df[df.fold != k]
        # validation (for picking the best epoch) = ~1/5 of the remaining docs
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        tr_idx, val_idx = next(inner.split(rest, rest.label, rest.doc))
        train, val = rest.iloc[tr_idx], rest.iloc[val_idx]
        assert not (set(train.doc) & set(val.doc) or set(train.doc) & set(test.doc) or set(val.doc) & set(test.doc))
        print(f"\n=== fold {k}: train {len(train)} / val {len(val)} / test {len(test)} sentences; "
              f"test docs: {sorted(test.doc.unique())}")

        cache = out_dir / f"fold{k}_pred_xlmr.csv"  # lets a crashed run resume without retraining finished folds
        if cache.exists():
            cached = pd.read_csv(cache, index_col=0)["pred_xlmr"]
            assert cached.index.equals(test.index), f"{cache} is from a different split - delete it"
            df.loc[test.index, "pred_xlmr"] = cached
            print(f"fold {k}: XLM-R predictions loaded from {cache.name}")
        else:
            df.loc[test.index, "pred_xlmr"] = train_fold(model_name, train, val, test, out_dir / f"fold{k}", cli.notebook, epochs)
            df.loc[test.index, ["pred_xlmr"]].to_csv(cache)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(vec.fit_transform(pd.concat([train, val]).text), pd.concat([train, val]).label)
        df.loc[test.index, "pred_tfidf"] = lr.predict(vec.transform(test.text))

        test = df.loc[test.index]
        for name, pred in [("XLM-R", test.pred_xlmr), ("TF-IDF+LR", test.pred_tfidf), ("always 1", np.ones(len(test)))]:
            rows.append({"fold": k, "model": name, **metrics(test.label, pred)})
        print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False))

    assert (df.pred_xlmr >= 0).all()  # every sentence predicted exactly once, out of fold
    per_fold = pd.DataFrame(rows)
    summary = per_fold.drop(columns="fold").groupby("model", sort=False).agg(["mean", "std"]).round(3)
    pooled = pd.DataFrame({m: metrics(df.label, p) for m, p in
                           [("XLM-R", df.pred_xlmr), ("TF-IDF+LR", df.pred_tfidf), ("always 1", np.ones(len(df)))]}).T.round(3)
    print("\n=== mean ± std over folds ===\n", summary.to_string())
    print("\n=== pooled out-of-fold predictions ===\n", pooled.to_string())

    per_fold.to_csv(out_dir / "per_fold_metrics.csv", index=False)
    pooled.to_csv(out_dir / "pooled_metrics.csv")
    df.to_csv(out_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(json.dumps(
        {"model": model_name, "notebook_hparams": cli.notebook, "epochs": epochs, "folds": N_FOLDS, "seed": SEED, "max_length": 256 if cli.notebook else MAX_LENGTH, "n": len(df)}, indent=2))
    print(f"\nSaved to {out_dir.relative_to(ROOT)} (git-ignored)")


if __name__ == "__main__":
    main()
