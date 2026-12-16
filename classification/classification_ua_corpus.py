"""Persuasion technique classification (Subtask 2: multi-label, 25 techniques) trained on Ukrainian sentences.

Data: ua_persuasion_sentences.jsonl, private and kept outside the repo (default: next to the repo folder;
--data PATH to point elsewhere). Never commit it or results/.
Evaluation: 5-fold cross-validation split by document, the same folds as detection/detection_ua_corpus.py,
plus every fold model is scored on the 460 PL test rows (translated, human labels), like the classification notebooks.
Metrics follow classification_parlamint_llm_2236.ipynb (threshold 0.3 and per-technique thresholds tuned on validation),
but training does not: the notebook baseline (lr 5e-5, no warmup, best epoch by micro F1 at 0.3) collapsed on UA.
Here: BCE with per-technique pos_weight (n_neg/n_pos, capped at 10), lr 2e-5 base / 1e-5 large, 10% warmup,
15 epochs, best epoch by val loss; batch 8 (large: x grad accum 2), max_len 256, fp16 base / fp32 large.

Run: python classification/classification_ua_corpus.py [--model xlm-roberta-large] [--final] [--data PATH]
"""
import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detection"))
from detection_ua_corpus import DATA_FILE, MARKUP, N_FOLDS, ROOT, SEED  # same data cleanup and folds as detection

PL_TEST = ROOT / "data" / "translated" / "pl_test_translated_lapa.csv"
EPOCHS = 15
GROUPS = {
    "Attack on Reputation": ["Name_Calling-Labeling", "Guilt_by_Association", "Doubt", "Appeal_to_Hypocrisy", "Questioning_the_Reputation"],
    "Justification": ["Flag_Waving", "Appeal_to_Authority", "Appeal_to_Popularity", "Appeal_to_Fear-Prejudice", "Appeal_to_Values"],
    "Distraction": ["Straw_Man", "Whataboutism", "Red_Herring", "Appeal_to_Pity"],
    "Simplification": ["Causal_Oversimplification", "False_Dilemma-No_Choice", "Consequential_Oversimplification", "False_Equivalence"],
    "Call": ["Slogans", "Conversation_Killer", "Appeal_to_Time"],
    "Manipulative Wording": ["Loaded_Language", "Obfuscation-Vagueness-Confusion", "Exaggeration-Minimisation", "Repetition"],
}
LABELS = [t for ts in GROUPS.values() for t in ts]
GROUP_IDX = [[LABELS.index(t) for t in ts] for ts in GROUPS.values()]
# UA annotation names -> shared-task names (Guilt_by_Association never occurs in the UA data)
UA_NAMES = {
    "Attack on Reputation: Name calling or labeling": "Name_Calling-Labeling",
    "Attack on Reputation: Casting Doubt": "Doubt",
    "Attack on Reputation: Appeal to Hypocrisy (To quoque)": "Appeal_to_Hypocrisy",
    "Attack on Reputation: Questioning the Reputation (Smears/Poisoning the Well)": "Questioning_the_Reputation",
    "Justification: Flag Waiving": "Flag_Waving",
    "Justification: Appeal to Authority": "Appeal_to_Authority",
    "Justification: Appeal to Popularity (Bandwagon)": "Appeal_to_Popularity",
    "Justification: Appeal to fear, prejudice": "Appeal_to_Fear-Prejudice",
    "Justification: Appeal to Values": "Appeal_to_Values",
    "Distraction: Misrepresentation of Someone’s Position (Strawman)": "Straw_Man",
    "Distraction: Switching topic (Whataboutism)": "Whataboutism",
    "Distraction: Introducing irrelevant Information (Red Herring)": "Red_Herring",
    "Distraction: Appeal to Pity": "Appeal_to_Pity",
    "Simplification: Causal Oversimplification": "Causal_Oversimplification",
    "Simplification: False dilemma or No Choice (Black-and-white Fallacy, Dictatorship)": "False_Dilemma-No_Choice",
    "Simplification: Consequential Oversimplification (Slippery slope)": "Consequential_Oversimplification",
    "Simplification: False Equivalence": "False_Equivalence",
    "Call: Slogans": "Slogans",
    "Call: Conversation killer (Thought-terminating cliché)": "Conversation_Killer",
    "Call: Appeal to Time (Kairos)": "Appeal_to_Time",
    "Manipulative Wording: Loaded Language": "Loaded_Language",
    "Manipulative Wording: Obfuscation, Intentional vagueness, Confusion": "Obfuscation-Vagueness-Confusion",
    "Manipulative Wording: Exaggeration or Minimisation": "Exaggeration-Minimisation",
    "Manipulative Wording: Repetition": "Repetition",
}
assert set(UA_NAMES.values()) <= set(LABELS)


def to_y(techs) -> np.ndarray:
    return np.array([[t in ts for t in LABELS] for ts in techs], dtype=np.float32)


def load_ua() -> pd.DataFrame:
    """Same cleanup and row order as detection_ua_corpus.load_data (so the folds match); techniques of duplicates are merged."""
    df = pd.read_json(DATA_FILE, lines=True, encoding="utf-8")
    df["text"] = df["text"].str.strip()
    df = df[~df["text"].str.match(MARKUP)]
    unknown = {l for ls in df["labels"] for l in ls} - set(UA_NAMES)
    assert not unknown, f"unmapped UA labels: {unknown}"
    df["techs"] = df["labels"].map(lambda ls: {UA_NAMES[l] for l in ls})
    df = (df.groupby("text", as_index=False, sort=False)
            .agg(doc=("doc", "first"), label=("has_persuasion", "max"), techs=("techs", lambda s: set().union(*s))))
    assert (df.label == df.techs.map(bool)).all()
    return df.reset_index(drop=True)


def load_pl_test() -> tuple[list[str], np.ndarray]:
    pl = pd.read_csv(PL_TEST)
    techs = pl["techniques"].map(lambda v: ast.literal_eval(v) if isinstance(v, str) else [])
    assert not {t for ts in techs for t in ts} - set(LABELS)
    return pl["content_uk"].fillna("").astype(str).tolist(), to_y(techs)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def scores(y, p, thr) -> dict:
    """y: gold 0/1 (n, 25); p: probabilities (n, 25); thr: one threshold or one per technique."""
    y, pred = y.astype(int), (p >= thr).astype(int)
    yg = np.stack([y[:, i].max(1) for i in GROUP_IDX], 1)
    pg = np.stack([pred[:, i].max(1) for i in GROUP_IDX], 1)
    return {
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y, pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y, pred, average="micro", zero_division=0),
        "group_micro_f1": f1_score(yg, pg, average="micro", zero_division=0),
        "group_macro_f1": f1_score(yg, pg, average="macro", zero_division=0),
        "detection_f1": f1_score(y.max(1), pred.max(1), zero_division=0),
        "techniques_predicted": int((pred.sum(0) > 0).sum()),
    }


def tune_thresholds(y, p, min_pos=3, default=0.3) -> np.ndarray:
    """Per technique, the threshold that maximises validation F1; techniques with < min_pos validation examples keep the default."""
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    thr = np.full(y.shape[1], default)
    for j in range(y.shape[1]):
        if y[:, j].sum() >= min_pos:
            thr[j] = grid[int(np.argmax([f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in grid]))]
    return thr


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, y, tokenizer):
        self.enc = tokenizer(list(texts), truncation=True, max_length=256)
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.y[i]}


def pos_weights(y: np.ndarray, cap: float = 10.0) -> torch.Tensor:
    """Per technique n_neg / n_pos, capped; techniques without positives get 1."""
    pos = y.sum(0)
    return torch.tensor(np.where(pos > 0, np.minimum((len(y) - pos) / np.maximum(pos, 1), cap), 1.0), dtype=torch.float)


class WeightedTrainer(Trainer):
    """BCE with pos_weight: with ~2% positives per technique, plain BCE sits at the label prior and predicts nothing."""
    def __init__(self, *args, pos_weight: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight
        self.model_accepts_loss_kwargs = False  # loss below is a per-batch mean: let Trainer divide it by grad accumulation

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs.logits, labels.to(outputs.logits.dtype), pos_weight=self.pos_weight.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def train_fold(model_name, train, val, test_sets, out: Path, save_to: Path | None = None):
    """Returns (val probs, [probs for each test set]). save_to: also save the best model, with tuned thresholds in its config."""
    set_seed(SEED)
    large = "large" in model_name
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={t: i for i, t in enumerate(LABELS)})
    # notebook baseline (lr 5e-5, no warmup, best epoch by micro F1 at 0.3) collapsed on UA: val micro F1 = 0 in all 8 epochs
    args = TrainingArguments(
        output_dir=str(out), learning_rate=1e-5 if large else 2e-5, num_train_epochs=EPOCHS, warmup_steps=0.1, seed=SEED,
        per_device_train_batch_size=8, per_device_eval_batch_size=32, gradient_accumulation_steps=2 if large else 1,
        fp16=torch.cuda.is_available() and not large,  # fp16 made large collapse
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch", save_total_limit=1, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", report_to="none")  # F1 at 0.3 is 0 early on, so it cannot pick an epoch
    trainer = WeightedTrainer(model=model, args=args, processing_class=tok, pos_weight=pos_weights(to_y(train.techs)),
                      train_dataset=TextDataset(train.text, to_y(train.techs), tok),
                      eval_dataset=TextDataset(val.text, to_y(val.techs), tok),
                      compute_metrics=lambda p: scores(p.label_ids, sigmoid(p.predictions), 0.3))
    trainer.train()
    probs = lambda texts, y: sigmoid(trainer.predict(TextDataset(texts, y, tok)).predictions)
    p_val = probs(val.text, to_y(val.techs))
    p_tests = [probs(texts, y) for texts, y in test_sets]
    if save_to:  # fp16 halves the size; fine for inference
        trainer.model.config.label_thresholds = dict(zip(LABELS, map(float, tune_thresholds(to_y(val.techs), p_val))))
        trainer.model.half().save_pretrained(save_to)
        tok.save_pretrained(save_to)
    shutil.rmtree(out, ignore_errors=True)  # checkpoints are large; only probabilities are kept
    return p_val, p_tests


def self_check():
    y = np.eye(25, dtype=np.float32)[np.arange(50) % 25]
    assert scores(y, y, 0.3)["micro_f1"] == 1.0 and scores(y, y, 0.3)["group_macro_f1"] == 1.0
    assert 0.2 <= tune_thresholds(y, y * 0.6 + 0.1)[0] <= 0.65
    assert to_y([{"Doubt"}])[0, LABELS.index("Doubt")] == 1 and to_y([set()]).sum() == 0
    # 100 rows: technique 0 has 1 positive (99 -> capped at 10), technique 1 none (1), technique 2 has 20 (80/20 = 4)
    y = np.zeros((100, 3), dtype=np.float32); y[0, 0] = 1; y[:20, 2] = 1
    assert pos_weights(y).tolist() == [10.0, 1.0, 4.0]


def main():
    global DATA_FILE  # --data replaces the default path for load_data / load_ua
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--final", action="store_true", help="train one model on all documents and save it")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="path to ua_persuasion_sentences.jsonl")
    cli = parser.parse_args()
    DATA_FILE = cli.data
    model_name = cli.model
    out_dir = ROOT / "results" / f"classification_ua_corpus_{model_name.split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    self_check()

    df = load_ua()
    pl_texts, pl_y = load_pl_test()
    if cli.final:  # ~20% of docs held out only to pick the best epoch and tune thresholds; metrics for reporting come from CV
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        tr_idx, val_idx = next(inner.split(df, df.label, df.doc))
        train, val = df.iloc[tr_idx], df.iloc[val_idx]
        assert not set(train.doc) & set(val.doc)
        save_to = out_dir / "final_model"
        p_val, (p_pl,) = train_fold(model_name, train, val, [(pl_texts, pl_y)], out_dir / "final_tmp", save_to=save_to)
        thr = tune_thresholds(to_y(val.techs), p_val)  # the same thresholds train_fold stored in the config
        info = {"model": model_name, "epochs": EPOCHS, "seed": SEED, "max_length": 256, "n_train": len(train), "n_val": len(val),
                "val_tuned": {k: round(v, 4) for k, v in scores(to_y(val.techs), p_val, thr).items()},
                "pl_test_tuned": {k: round(v, 4) for k, v in scores(pl_y, p_pl, thr).items()}}
        (save_to / "training_config.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2), f"\nsaved to {save_to}")
        return
    y_all = to_y(df.techs)
    print(f"{len(df)} UA sentences, {df.label.sum()} persuasive, {df.doc.nunique()} docs; PL test {len(pl_y)} | CUDA: {torch.cuda.is_available()}")
    pd.DataFrame({"UA": y_all.sum(0).astype(int), "PL test": pl_y.sum(0).astype(int)}, index=LABELS).to_csv(out_dir / "label_counts.csv")

    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = np.full(len(df), -1)
    for k, (_, test_idx) in enumerate(outer.split(df, df.label, df.doc)):
        folds[test_idx] = k
    oof_p, oof_thr = np.zeros_like(y_all), np.zeros_like(y_all)
    rows = []
    for k in range(N_FOLDS):
        test, rest = df[folds == k], df[folds != k]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)  # validation = ~1/5 of the remaining docs
        tr_idx, val_idx = next(inner.split(rest, rest.label, rest.doc))
        train, val = rest.iloc[tr_idx], rest.iloc[val_idx]
        assert not (set(train.doc) & set(val.doc) or set(train.doc) & set(test.doc) or set(val.doc) & set(test.doc))
        print(f"\n=== fold {k}: train {len(train)} / val {len(val)} / test {len(test)}")

        p_val, (p_test, p_pl) = train_fold(model_name, train, val, [(test.text, y_all[folds == k]), (pl_texts, pl_y)], out_dir / f"fold{k}")
        thr = tune_thresholds(to_y(val.techs), p_val)
        oof_p[folds == k], oof_thr[folds == k] = p_test, thr
        for test_name, y, p in [("UA fold", y_all[folds == k], p_test), ("PL test", pl_y, p_pl)]:
            for thr_name, t in [("0.3", 0.3), ("tuned", thr)]:
                rows.append({"fold": k, "test": test_name, "threshold": thr_name, **scores(y, p, t)})
        print(pd.DataFrame(rows[-4:]).drop(columns="fold").round(3).to_string(index=False))

    per_fold = pd.DataFrame(rows)
    summary = per_fold.drop(columns="fold").groupby(["test", "threshold"]).agg(["mean", "std"]).round(3)
    pooled = pd.DataFrame({"0.3": scores(y_all, oof_p, 0.3), "tuned": scores(y_all, oof_p, oof_thr)}).T.round(3)
    per_tech = pd.DataFrame({"support": y_all.sum(0).astype(int),
                             "f1_tuned": f1_score(y_all.astype(int), (oof_p >= oof_thr).astype(int), average=None, zero_division=0).round(3)},
                            index=LABELS).sort_values("support", ascending=False)
    print("\n=== mean ± std over folds ===\n", summary.to_string())
    print("\n=== UA pooled out-of-fold ===\n", pooled.to_string())
    print("\n=== UA per technique (pooled, tuned) ===\n", per_tech.to_string())

    per_fold.to_csv(out_dir / "per_fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary_metrics.csv")
    pooled.to_csv(out_dir / "pooled_metrics.csv")
    per_tech.to_csv(out_dir / "per_technique.csv")
    pd.DataFrame(oof_p, columns=LABELS).assign(text=df.text, doc=df.doc, gold=df.techs.map(sorted)).to_csv(
        out_dir / "oof_probabilities.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(json.dumps({"model": model_name, "folds": N_FOLDS, "seed": SEED, "epochs": EPOCHS, "lr": "2e-5 base / 1e-5 large", "pos_weight_cap": 10, "best_epoch_by": "eval_loss", "max_length": 256, "n": len(df)}, indent=2))
    print(f"\nSaved to {out_dir.relative_to(ROOT)} (git-ignored)")


if __name__ == "__main__":
    main()
