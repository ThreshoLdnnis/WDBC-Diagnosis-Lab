"""Compare preprocessing and classifiers within the original 455 training records."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def candidates():
    for name in ("logistic", "sqrt_logistic"):
        for c in (0.01, 0.1, 1, 10):
            steps = [StandardScaler(), LogisticRegression(C=c, max_iter=2000)]
            if name == "sqrt_logistic":
                steps.insert(0, FunctionTransformer(np.sqrt))
            yield name, make_pipeline(*steps)
    for c in (1, 10):
        for gamma in (0.01, "scale", 0.1):
            yield "rbf_svm", make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma))


def tune_and_predict(x, y, xt, folds):
    best = {}
    for name, model in candidates():
        scores = np.empty(len(y))
        fold_aucs = []
        for a, b in folds:
            model.fit(x[a], y[a])
            scores[b] = model.decision_function(x[b])
            fold_aucs.append(roc_auc_score(y[b], scores[b]))
        auc = np.mean(fold_aucs)
        if name not in best or auc > best[name][0]:
            best[name] = auc, model, scores
    for name, (_, model, scores) in best.items():
        fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
        held_out = model.fit(x, y).decision_function(xt)
        targets = (0.97, 0.98) if name == "logistic" else (0.97,)
        for target in targets:
            allowed = np.flatnonzero(tpr >= target)
            threshold = thresholds[allowed[np.argmin(fpr[allowed])]]
            variant = "logistic_98" if target == 0.98 else name
            yield variant, held_out, held_out >= threshold


def main():
    data = load_breast_cancer()
    labels = (data.target == 0).astype(int)
    idx, reserved = train_test_split(np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=42)
    assert len(idx) == 455 and len(reserved) == 114 and not np.intersect1d(idx, reserved).size
    x, y = data.data[idx], labels[idx]
    assert np.bincount(y).tolist() == [285, 170]
    repeats = []
    for seed in (43, 77, 113, 173, 251):
        n_by_model = {}
        aucs = {}
        seen = np.zeros(len(y), dtype=int)
        for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)):
            seen[b] += 1
            inner = list(StratifiedKFold(5, shuffle=True, random_state=seed + i + 1000).split(x[a], y[a]))
            for name, scores, predictions in tune_and_predict(x[a], y[a], x[b], inner):
                counts = confusion_matrix(y[b], predictions, labels=[0, 1]).ravel()
                n_by_model.setdefault(name, np.zeros(4, dtype=int))[:] += counts
                aucs.setdefault(name, []).append(roc_auc_score(y[b], scores))
        assert np.all(seen == 1)
        summary = {}
        for name, (tn, fp, fn, tp) in n_by_model.items():
            assert tn + fp == 285 and fn + tp == 170
            summary[name] = dict(auc=float(np.mean(aucs[name])), recall=tp/170, specificity=tn/285,
                                 accuracy=(tp+tn)/455, precision=tp/(tp+fp), fn=int(fn), fp=int(fp))
        repeats.append(summary)
        print(f"seed {seed}: {summary}", flush=True)
    average = {name: {key: float(np.mean([repeat[name][key] for repeat in repeats]))
                      for key in metrics} for name, metrics in repeats[0].items()}
    print("AVERAGE", json.dumps(average))
    Path(__file__).with_suffix(".json").write_text(json.dumps(dict(repeats=repeats, average=average), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
