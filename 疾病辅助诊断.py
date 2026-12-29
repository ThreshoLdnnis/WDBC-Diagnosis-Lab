"""计算机实践三 · 命题二：疾病辅助诊断

离线数据由 scikit-learn 提供。依赖：numpy、scikit-learn、matplotlib。
直接运行：python 疾病辅助诊断.py
现场弹出图窗：python 疾病辅助诊断.py --show
默认将指标与四幅图保存到本文件旁的“实验结果”文件夹。
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 42
DEPTHS = (1, 2, 3, 4, 5, 6, 8, None)
C_VALUES = (0.01, 0.1, 1.0, 10.0)
STAGES = (20, 60, 120)
TARGET_RECALL = 0.97
LABEL = {"lr": "L2 逻辑回归", "tree": "决策树", "boost": "梯度提升树"}
MORPHOLOGY = {
    "radius": "半径", "texture": "纹理", "perimeter": "周长", "area": "面积",
    "smoothness": "平滑度", "compactness": "紧凑度", "concavity": "凹陷程度",
    "concave points": "凹点数", "symmetry": "对称性", "fractal dimension": "分形维数",
}


def feature_label(name):
    if name.startswith("mean "):
        return MORPHOLOGY[name[5:]] + "均值"
    if name.startswith("worst "):
        return MORPHOLOGY[name[6:]] + "极端均值"
    return MORPHOLOGY[name.removesuffix(" error")] + "标准误"


def estimator(family, value):
    if family == "lr":
        # 缩放器在每次 fit 时只接触该折训练数据；C 越小，默认 L2 惩罚越强。
        return make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=2000))
    if family == "tree":
        return DecisionTreeClassifier(max_depth=value, min_samples_leaf=3, random_state=SEED)
    return GradientBoostingClassifier(n_estimators=value, learning_rate=0.05,
                                      max_depth=2, min_samples_leaf=5, random_state=SEED)


def cv_row(value, train_scores, valid_scores):
    return dict(value=value, train_auc=float(np.mean(train_scores)),
                auc=float(np.mean(valid_scores)), sd=float(np.std(valid_scores, ddof=1)))


def cross_validate_model(model, x, y, folds, value):
    train_scores, valid_scores = [], []
    for train, valid in folds:
        fitted = clone(model).fit(x[train], y[train])
        for rows, scores in ((train, train_scores), (valid, valid_scores)):
            scores.append(roc_auc_score(y[rows], fitted.predict_proba(x[rows])[:, 1]))
    return cv_row(value, train_scores, valid_scores)


def boosting_experiment(x, y, folds):
    # 同一长序列中的第 t 个前缀就是由 t 棵树组成的模型。
    stages_to_plot = [1] + list(range(5, max(STAGES) + 1, 5))
    folds_loss = []
    areas = {t: ([], []) for t in STAGES}
    for train, valid in folds:
        model = estimator("boost", max(STAGES)).fit(x[train], y[train])
        train_path = model.staged_predict_proba(x[train])
        valid_path = model.staged_predict_proba(x[valid])
        trace = []
        for step, (p_train, p_valid) in enumerate(zip(train_path, valid_path), start=1):
            if step in stages_to_plot:
                trace.append([log_loss(y[train], p_train), log_loss(y[valid], p_valid)])
            if step in areas:
                areas[step][0].append(roc_auc_score(y[train], p_train[:, 1]))
                areas[step][1].append(roc_auc_score(y[valid], p_valid[:, 1]))
        folds_loss.append(trace)
    average = np.mean(folds_loss, axis=0)
    curve = dict(stages=stages_to_plot, train=average[:, 0].tolist(), valid=average[:, 1].tolist())
    return [cv_row(t, *areas[t]) for t in STAGES], curve


def threshold_for_recall(y, scores):
    # 在训练折外预测中，先满足召回约束，再选假阳性率最低的点；并列取最高阈值。
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    usable = np.flatnonzero(tpr >= TARGET_RECALL)
    i = usable[np.argmin(fpr[usable])]
    return float(thresholds[i])


def metrics(y, scores, cutoff=0.5):
    pred = (scores >= cutoff).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(accuracy=float(accuracy_score(y, pred)), recall=float(recall_score(y, pred)),
                specificity=tn / (tn + fp), precision=float(precision_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred)), auc=float(roc_auc_score(y, scores)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def explain_case(model, x_test, y_test, test_ids, names):
    # 以原始 0.5 阈值选取最接近分界线的漏判；若无漏判，选最接近分界线的样本。
    scores = model.predict_proba(x_test)[:, 1]
    candidates = np.flatnonzero((y_test == 1) & (scores < 0.5))
    if not len(candidates):
        candidates = np.arange(len(y_test))
    row = int(candidates[np.argmin(np.abs(scores[candidates] - 0.5))])
    z = model[0].transform(x_test[[row]])[0]
    weights = model[1].coef_[0]
    terms = z * weights
    order = np.argsort(-np.abs(terms))
    top = [dict(name=str(names[j]), cn=feature_label(names[j]), raw=float(x_test[row, j]),
                z=float(z[j]), beta=float(weights[j]), term=float(terms[j])) for j in order[:4]]
    return dict(index=int(test_ids[row]), truth=int(y_test[row]), p=float(scores[row]),
                intercept=float(model[1].intercept_[0]), top=top, other=float(terms[order[4:]].sum()),
                logit=float(model.decision_function(x_test[[row]])[0]))


def run_experiment():
    data = load_breast_cancer()
    x = data.data
    y = (data.target == 0).astype(int)  # 将恶性置为正类，所有概率、召回及 F1 口径一致。
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    xt, yt = x[train], y[train]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(xt, yt))
    info = dict(n=len(y), features=x.shape[1], missing=int(np.isnan(x).sum()),
                duplicate_rows=int(len(x) - len(np.unique(x, axis=0))),
                all_counts=np.bincount(y).tolist(), train_counts=np.bincount(yt).tolist(),
                test_counts=np.bincount(y[test]).tolist(),
                correlation=float(np.corrcoef(xt[:, 0], xt[:, 2])[0, 1]))
    print(f"数据：{len(y)} 条记录，{x.shape[1]} 个特征，缺失值 {info['missing']}。")
    print(f"良性/恶性例数：全体 {info['all_counts']}，训练 {info['train_counts']}，测试 {info['test_counts']}。")
    print("开始训练。五折仅在训练集内划分，恶性为正类。", flush=True)
    grid = {}
    for family, values in (("lr", C_VALUES), ("tree", DEPTHS)):
        grid[family] = [cross_validate_model(estimator(family, v), xt, yt, folds, v) for v in values]
    grid["boost"], curve = boosting_experiment(xt, yt, folds)
    for step, a, b in zip(curve["stages"], curve["train"], curve["valid"]):
        if step in (1, *STAGES):
            print(f"梯度提升第 {step:3} 轮  训练 Loss {a:.4f}  验证 Loss {b:.4f}")
    # 候选按复杂度从低到高排列，同分时沿用前一个较简单的候选。
    best = {family: max(rows, key=lambda r: r["auc"]) for family, rows in grid.items()}
    winner = max(best, key=lambda k: best[k]["auc"])
    for family, row in best.items():
        print(f"{LABEL[family]} 参数 {row['value']}  五折 AUC {row['auc']:.4f} ± {row['sd']:.4f}")
    base = estimator(winner, best[winner]["value"])
    oof = cross_val_predict(base, xt, yt, cv=folds, method="predict_proba")[:, 1]
    cutoff = threshold_for_recall(yt, oof)
    print(f"验证阶段选定 {LABEL[winner]}。折外召回目标 {TARGET_RECALL:.0%}，备选阈值 {cutoff:.4f}。")

    # 噪声压力测试不使用留出集。相同样本、相同折、相同模拟噪声，比较两种惩罚强度。
    noise = np.random.default_rng(SEED).normal(size=(len(xt), 30))
    augmented = np.column_stack((xt, noise))
    stress = []
    for c in (best["lr"]["value"], 1000.0):
        model = estimator("lr", c)
        clean = cross_validate_model(model, xt, yt, folds, c)
        noisy = cross_validate_model(model, augmented, yt, folds, c)
        stress.append(dict(c=c, clean=clean["auc"], noisy=noisy["auc"], noisy_train=noisy["train_auc"]))

    # 处理方案已冻结。现在一次性在相同留出集上评估各模型及预定的备选阈值。
    scores_by_model, fitted, results = {}, {}, {}
    for family, row in best.items():
        model = estimator(family, row["value"]).fit(xt, yt)
        fitted[family] = model
        scores_by_model[family] = model.predict_proba(x[test])[:, 1]
        results[family] = metrics(y[test], scores_by_model[family])
    alt = metrics(y[test], scores_by_model[winner], cutoff)
    case = explain_case(fitted["lr"], x[test], y[test], test, data.feature_names)
    weights = fitted["lr"][1].coef_[0]
    top_weights = [(feature_label(data.feature_names[i]), float(weights[i]))
                   for i in np.argsort(-np.abs(weights))[:5]]
    tree = fitted["tree"].tree_
    root = dict(name=feature_label(data.feature_names[tree.feature[0]]),
                cutoff=float(tree.threshold[0]), leaves=int(fitted["tree"].get_n_leaves()))
    print("\n独立测试集（阈值 0.5，恶性为正类）")
    for family, m in results.items():
        print(f"{LABEL[family]}  准确率 {m['accuracy']:.3f}  召回 {m['recall']:.3f}  "
              f"特异度 {m['specificity']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc']:.3f}  "
              f"漏判 {m['fn']}  误报 {m['fp']}")
    print(f"备选阈值 {cutoff:.4f}：召回 {alt['recall']:.3f}，特异度 {alt['specificity']:.3f}，"
          f"漏判 {alt['fn']}，误报 {alt['fp']}。")
    print(f"解释样本（原始行号从 0 起）{case['index']}：逻辑回归恶性得分 {case['p']:.4f}。")
    return dict(info=info, grid=grid, curve=curve, winner=winner, best=best, stress=stress,
                results=results, cutoff=cutoff, oof=metrics(yt, oof, cutoff), alternative=alt,
                case=case, top_weights=top_weights, root=root, sklearn_version=sklearn.__version__)


def draw_figures(r, dest, show):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap

    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((f for f in ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
                             "WenQuanYi Zen Hei") if f in available), None)
    if cjk:
        plt.rcParams["font.family"] = [cjk, "DejaVu Sans"]
    navy, steel = "#132D68", "#567699"
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11, "text.color": navy,
                         "axes.titlecolor": navy, "axes.labelcolor": "#334762",
                         "axes.edgecolor": "#718095", "xtick.color": "#394B64",
                         "ytick.color": "#394B64", "grid.color": "#8193AA"})
    def local(cn, en):
        return cn if cjk else en

    def save(fig, filename):
        fig.tight_layout(pad=1.0)
        fig.savefig(dest / filename, dpi=175, facecolor="white")
        if not show:
            plt.close(fig)

    pairs = [(navy, "o", local("训练折", "Training fold")),
             ("#997521", "s", local("验证折", "Validation fold"))]
    grid = r["grid"]["tree"]
    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    for key, (color, marker, label) in zip(("train_auc", "auc"), pairs):
        ax.plot(range(len(grid)), [v[key] for v in grid], color=color, marker=marker, label=label)
    ax.set_xticks(range(len(grid)), [str(d) if d else local("不限", "None") for d in DEPTHS])
    ax.set(xlabel=local("最大树深", "Maximum depth"), ylabel="ROC-AUC",
           title=local("决策树深度与五折平均 AUC", "Tree depth and mean five-fold AUC"))
    ax.grid(axis="y", alpha=.19)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "01_tree_depth.png")

    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    for key, (color, marker, label) in zip(("train", "valid"), pairs):
        ax.plot(r["curve"]["stages"], r["curve"][key], color=color, marker=marker,
                markevery=4, label=label)
    ax.set(xlabel=local("提升轮数（树的棵数）", "Boosting stage"), ylabel=local("对数损失", "Log loss"),
           title=local("逐轮训练与验证对数损失", "Training and validation log loss by stage"))
    ax.grid(axis="y", alpha=.19)
    ax.legend(frameon=False)
    save(fig, "02_boost_loss.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15))
    classes = [local("良性", "Benign"), local("恶性", "Malignant")]
    blues = LinearSegmentedColormap.from_list("count_blues", ["#F4F7FC", "#486D97", navy])
    for ax, m, t in zip(axes, [r["results"][r["winner"]], r["alternative"]], [0.5, r["cutoff"]]):
        matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(matrix, cmap=blues, vmin=0, vmax=max(r["info"]["test_counts"]))
        for (i, j), n in np.ndenumerate(matrix):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=16,
                    color="white" if n > .48 * max(r["info"]["test_counts"]) else navy)
        ax.set_xticks([0, 1], classes)
        ax.set_yticks([0, 1], classes)
        ax.set(xlabel=local("预测类别", "Predicted class"), ylabel=local("真实类别", "Actual class"),
               title=f"{local('阈值', 'Threshold')} = {t:.4f}")
        ax.tick_params(length=0)
    save(fig, "03_confusion.png")

    fig, ax = plt.subplots(figsize=(7.8, 2.95))
    terms = r["case"]["top"][::-1]
    ax.barh([local(v["cn"], v["name"]) for v in terms], [v["term"] for v in terms],
            color=[steel if v["term"] < 0 else navy for v in terms])
    ax.axvline(0, color="#394B64", linewidth=1)
    ax.set(xlabel=local("对恶性对数优势的贡献（标准化值 × 系数）", "Contribution to malignant log-odds"),
           ylabel=local("形态特征", "Feature"), title=local("单例判定中绝对值最大的四项贡献",
                                                        "Four largest absolute contributions for one case"))
    ax.grid(axis="x", alpha=.19)
    save(fig, "04_case.png")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="绘图结束后同时显示图窗，关闭图窗退出。")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "实验结果",
                        help="结果文件夹（可选）。")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = run_experiment()
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    draw_figures(report, args.output, args.show)
    print(f"四张图表和指标已保存至 {args.output.resolve()}")


if __name__ == "__main__":
    main()
