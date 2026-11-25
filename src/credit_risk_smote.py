"""
Класифікатор кредитного ризику: базова модель проти SMOTE.

Курсова робота з дисципліни «Методи та системи штучного інтелекту».

Дані: UCI «Default of Credit Card Clients» (Yeh I-C., Lien C-H., 2009),
30 000 клієнтів, цільова змінна y = дефолт у наступному місяці.
Файл: CSV з колонками x1..x23, y (версія з OpenML id=42477).

Запуск:
    python credit_risk_smote.py --data credit_default.csv --out results

ЄДИНИЙ ПРОТОКОЛ (однаковий для базової лінії та всіх варіантів):
  * стратифіковане розбиття 80/20, seed = 42; тест не використовується
    ні для підбору моделі, ні для підбору порогу;
  * однакова передобробка: масштабування числових ознак, категорії
    (стать, освіта, сімейний стан) кодуються one-hot;
  * SMOTENC застосовується ТІЛЬКИ до навчальної частини кожного фолду
    (всередині imblearn.Pipeline), тому витоку даних немає;
  * гіперпараметри моделей фіксовані й однакові для всіх варіантів;
  * критерій успіху зафіксований у коді до першого запуску (див. константи).

Базова лінія (зафіксована заздалегідь): логістична регресія без балансування.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import imblearn
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------------
# Параметри експерименту (зафіксовані до першого запуску)
# ----------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_BOOT = 1000
THRESHOLD = 0.5

# Додатковий експеримент: штучне зменшення частки дефолтів у НАВЧАЛЬНІЙ вибірці
# (тест лишається з оригінальною часткою). Рівні та кількість повторів зафіксовані.
IMBALANCE_LEVELS = [0.10, 0.05, 0.02]
IMBALANCE_REPS = 3

# Критерій успіху для пари «LR baseline» -> «LR + SMOTE» на тестовій вибірці:
MIN_RECALL_GAIN = 0.05   # Recall класу «дефолт» зростає щонайменше на 5 п.п.
MAX_PRAUC_DROP = 0.02    # PR-AUC падає не більше ніж на 0,02

RENAME = {
    "x1": "LIMIT_BAL", "x2": "SEX", "x3": "EDUCATION", "x4": "MARRIAGE", "x5": "AGE",
    **{f"x{6 + i}": f"PAY_{i + 1}" for i in range(6)},        # статус погашення, 1 = найновіший місяць
    **{f"x{12 + i}": f"BILL_AMT{i + 1}" for i in range(6)},   # сума рахунку
    **{f"x{18 + i}": f"PAY_AMT{i + 1}" for i in range(6)},    # сума платежу
    "y": "default",
}
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
NUM_COLS = (
    ["LIMIT_BAL", "AGE"]
    + [f"PAY_{i}" for i in range(1, 7)]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

# Параметри, що залежать від датасету; змінюються функцією configure().
SCALER_KIND = "standard"        # "standard" або "quantile"
POS_NAME = "дефолт"             # назва позитивного класу для підписів


def configure(dataset: str) -> None:
    """Задає колонки та параметри передобробки для обраного датасету."""
    global NUM_COLS, CAT_COLS, SCALER_KIND, POS_NAME, IMBALANCE_LEVELS
    if dataset == "credit":
        return                                   # значення за замовчуванням (UCI Credit Card)
    if dataset == "bankruptcy":
        CAT_COLS = []
        SCALER_KIND = "quantile"                 # ознаки мають розкид до 1e10 та сильну скошеність
        POS_NAME = "банкрутство"
        IMBALANCE_LEVELS = [0.02, 0.01, 0.005]   # оригінальна частка ≈ 3,2%
        return
    sys.exit(f"Невідомий датасет: {dataset}")


MODEL_NAMES = [
    "LR baseline", "LR + SMOTE", "LR + class_weight",
    "RF baseline", "RF + SMOTE", "RF + class_weight",
]
COLORS = {"baseline": "#7F7F7F", "SMOTE": "#4C78A8", "class_weight": "#F58518"}


def variant(name: str) -> str:
    return name.split(" ", 1)[1].replace("+ ", "")


# ----------------------------------------------------------------------------
# Дані
# ----------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Файл даних не знайдено: {path}. Вкажіть шлях через --data.")
    df = pd.read_csv(path)
    if "x1" in df.columns:
        df = df.rename(columns=RENAME)
    missing = set(NUM_COLS + CAT_COLS + ["default"]) - set(df.columns)
    if missing:
        sys.exit(f"У файлі немає очікуваних колонок: {sorted(missing)}")
    if df[NUM_COLS + CAT_COLS + ["default"]].isna().any().any():
        sys.exit("У даних є пропуски; цей скрипт розрахований на повні дані.")
    if set(df["default"].unique()) - {0, 1}:
        sys.exit("Цільова змінна має містити лише 0 та 1.")
    return df


def load_bankruptcy(path: Path) -> pd.DataFrame:
    """UCI Taiwanese Bankruptcy Prediction (Liang et al., 2016): 6819 компаній, 95 ознак."""
    global NUM_COLS
    if not path.exists():
        sys.exit(f"Файл даних не знайдено: {path}. Вкажіть шлях через --data.")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]            # у назвах є ведучі пробіли
    if "Bankrupt?" not in df.columns:
        sys.exit("У файлі немає цільової колонки 'Bankrupt?'.")
    df = df.rename(columns={"Bankrupt?": "default"})
    if df.isna().any().any():
        sys.exit("У даних є пропуски; цей скрипт розрахований на повні дані.")
    if set(df["default"].unique()) - {0, 1}:
        sys.exit("Цільова змінна має містити лише 0 та 1.")
    features = [c for c in df.columns if c != "default"]
    const = [c for c in features if df[c].nunique() <= 1]
    if const:
        print(f"Видалено константні колонки: {const}")
    NUM_COLS = [c for c in features if c not in const]
    return df[NUM_COLS + ["default"]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Приводить недокументовані коди категорій до допустимих (за описом UCI)."""
    if not CAT_COLS:
        return df.copy()
    df = df.copy()
    # EDUCATION: 1 аспірантура, 2 університет, 3 школа, 4 інше. Коди 0, 5, 6 -> 4
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)
    # MARRIAGE: 1 одружений, 2 неодружений, 3 інше. Код 0 -> 3
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)
    return df


# ----------------------------------------------------------------------------
# Моделі
# ----------------------------------------------------------------------------
def build_pipeline(model, use_smote: bool) -> Pipeline:
    """Спільна передобробка + (опційно) SMOTENC + модель.

    Порядок колонок на вході: спочатку числові, потім категоріальні.
    SMOTENC працює зі змішаними даними: інтерполює числові ознаки, а для
    категоріальних бере найчастішу категорію серед сусідів.
    """
    n_num = len(NUM_COLS)
    cat_idx = list(range(n_num, n_num + len(CAT_COLS)))
    scaler = (QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED)
              if SCALER_KIND == "quantile" else StandardScaler())
    scale = ColumnTransformer(
        [("num", scaler, list(range(n_num))), ("cat", "passthrough", cat_idx)],
        sparse_threshold=0,
    )
    steps = [("scale", scale)]
    if cat_idx:
        if use_smote:
            steps.append(("smote", SMOTENC(categorical_features=cat_idx, random_state=SEED)))
        steps.append(
            (
                "encode",
                ColumnTransformer(
                    [("ohe", OneHotEncoder(handle_unknown="ignore"), cat_idx)],
                    remainder="passthrough",
                    sparse_threshold=0,
                ),
            )
        )
    elif use_smote:                                  # лише числові ознаки: звичайний SMOTE
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def lr(class_weight=None):
    return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=SEED)


def rf(class_weight=None):
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight=class_weight,
        n_jobs=-1, random_state=SEED,
    )


def build_models() -> dict[str, Pipeline]:
    return {
        "LR baseline": build_pipeline(lr(), False),
        "LR + SMOTE": build_pipeline(lr(), True),
        "LR + class_weight": build_pipeline(lr("balanced"), False),
        "RF baseline": build_pipeline(rf(), False),
        "RF + SMOTE": build_pipeline(rf(), True),
        "RF + class_weight": build_pipeline(rf("balanced"), False),
    }


# ----------------------------------------------------------------------------
# Метрики
# ----------------------------------------------------------------------------
METRIC_KEYS = ["pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy"]


def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float = THRESHOLD) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": float((pred == y).mean()),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Поріг, що максимізує F1 класу «дефолт» (підбирається лише на train)."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.argmax(f1))])


def paired_bootstrap(y, p_a, p_b, n_boot=N_BOOT, seed=SEED) -> pd.DataFrame:
    """Парний bootstrap різниці метрик (b мінус a) на тестовій вибірці."""
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in METRIC_KEYS}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        ma, mb = compute_metrics(y[i], p_a[i]), compute_metrics(y[i], p_b[i])
        for k in METRIC_KEYS:
            diffs[k].append(mb[k] - ma[k])
    rows = []
    for k, v in diffs.items():
        v = np.asarray(v)
        rows.append({
            "metric": k,
            "mean_diff": v.mean(),
            "ci95_low": np.percentile(v, 2.5),
            "ci95_high": np.percentile(v, 97.5),
        })
    return pd.DataFrame(rows)


def subsample_minority(X: pd.DataFrame, y: np.ndarray, prevalence: float, seed: int):
    """Лишає всі негативні приклади й випадкову підмножину позитивних так,
    щоб частка дефолтів у вибірці дорівнювала prevalence."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = min(max(int(round(prevalence / (1 - prevalence) * len(neg))), 10), len(pos))
    keep = np.sort(np.concatenate([neg, rng.choice(pos, size=n_pos, replace=False)]))
    return X.iloc[keep], y[keep]


def run_imbalance_experiment(X_tr, y_tr, X_te, y_te, base_test: pd.DataFrame) -> pd.DataFrame:
    """Порівняння baseline та SMOTE за різної сили дисбалансу у train.

    Рівень з оригінальною часткою береться з основного експерименту.
    Поріг класифікації фіксований (0.5), тест не змінюється.
    """
    pairs = ["LR baseline", "LR + SMOTE", "RF baseline", "RF + SMOTE"]
    models = build_models()
    orig = float(round(y_tr.mean(), 3))
    rows = [
        {"prevalence": orig, "model": n, "rep": 0, **base_test.loc[n, METRIC_KEYS].to_dict()}
        for n in pairs
    ]
    for prev in IMBALANCE_LEVELS:
        for rep in range(IMBALANCE_REPS):
            Xs, ys = subsample_minority(X_tr, y_tr, prev, SEED + rep)
            for n in pairs:
                p = clone(models[n]).fit(Xs, ys).predict_proba(X_te)[:, 1]
                rows.append({"prevalence": prev, "model": n, "rep": rep, **compute_metrics(y_te, p)})
            print(f"   дисбаланс {prev:.0%}, повтор {rep + 1}/{IMBALANCE_REPS}: train {len(ys)} "
                  f"(дефолтів {int(ys.sum())})", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Графіки
# ----------------------------------------------------------------------------
def plot_imbalance(imb: pd.DataFrame, path: Path) -> None:
    levels = sorted(imb["prevalence"].unique(), reverse=True)
    xs = list(range(len(levels)))
    names = ["LR baseline", "LR + SMOTE", "RF baseline", "RF + SMOTE"]
    titles = {"recall": f"Recall ({POS_NAME})", "f1": f"F1 ({POS_NAME})", "pr_auc": "PR-AUC"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for a, (k, t) in zip(axes, titles.items()):
        for n in names:
            s = imb[imb["model"] == n].groupby("prevalence")[k].agg(["mean", "std"]).reindex(levels)
            a.errorbar(xs, s["mean"], yerr=s["std"].fillna(0), capsize=3, marker="o",
                       color=COLORS[variant(n)], ls="-" if n.startswith("LR") else "--", label=n)
        a.set_xticks(xs, [f"{lv * 100:.3g}%" for lv in levels])
        a.set_xlabel(f"Частка позитивного класу ({POS_NAME}) у навчальній вибірці")
        a.set_title(t)
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
def plot_eda(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["default"].value_counts().sort_index()
    ax[0].bar(["Клас 0", f"Клас 1 ({POS_NAME})"], counts.values, color=["#4C78A8", "#E45756"])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}\n({v / len(df):.1%})".replace(",", " "), ha="center", va="bottom")
    ax[0].set_ylim(0, counts.max() * 1.2)
    ax[0].set_title("Розподіл класів")
    ax[0].set_ylabel("Кількість спостережень")

    # Друга панель: частка позитивного класу за найсильнішою ознакою
    if "PAY_1" in df.columns:
        feat = "PAY_1"
        groups = df[feat]
    else:
        feat = df[NUM_COLS].corrwith(df["default"]).abs().idxmax()
        groups = pd.qcut(df[feat], 10, duplicates="drop")
    rate = df.groupby(groups, observed=True)["default"].mean()
    labels = [str(i) if feat == "PAY_1" else f"{k + 1}" for k, i in enumerate(rate.index)]
    ax[1].bar(labels, rate.values, color="#4C78A8")
    ax[1].axhline(df["default"].mean(), ls="--", color="gray", label=f"Середня частка ({POS_NAME})")
    ax[1].set_title(f"Частка за ознакою «{feat[:38]}»" + ("" if feat == "PAY_1" else " (децилі)"))
    ax[1].set_xlabel("Статус погашення за останній місяць" if feat == "PAY_1" else "Дециль ознаки")
    ax[1].set_ylabel(f"Частка: {POS_NAME}")
    ax[1].legend()
    for s in ("top", "right"):
        for a in ax:
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pr(y_test, probs: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for a, fam in zip(ax, ["LR", "RF"]):
        for name in [n for n in MODEL_NAMES if n.startswith(fam)]:
            pr, rc, _ = precision_recall_curve(y_test, probs[name])
            ap = average_precision_score(y_test, probs[name])
            a.plot(rc, pr, color=COLORS[variant(name)], label=f"{name} (PR-AUC = {ap:.3f})")
        a.axhline(y_test.mean(), ls=":", color="black", label="Випадковий класифікатор")
        a.set_title("Логістична регресія" if fam == "LR" else "Random Forest")
        a.set_xlabel("Recall")
        a.legend(loc="upper right", fontsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(y_test, probs: dict, path: Path) -> None:
    names = ["LR baseline", "LR + SMOTE", "RF baseline", "RF + SMOTE"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for a, name in zip(axes.ravel(), names):
        cm = confusion_matrix(y_test, (probs[name] >= THRESHOLD).astype(int))
        norm = cm / cm.sum(axis=1, keepdims=True)
        a.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.1%})", ha="center", va="center",
                       color="white" if norm[i, j] > 0.55 else "black")
        a.set_xticks([0, 1], ["Прогноз: 0", "Прогноз: 1"])
        a.set_yticks([0, 1], ["Факт: 0", "Факт: 1"])
        a.set_title(f"{name} (поріг {THRESHOLD})")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metrics(test_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    titles = {"recall": f"Recall ({POS_NAME})", "precision": f"Precision ({POS_NAME})",
              "f1": f"F1 ({POS_NAME})", "pr_auc": "PR-AUC"}
    order = MODEL_NAMES[::-1]
    for a, (k, t) in zip(axes, titles.items()):
        vals = [test_df.loc[n, k] for n in order]
        a.barh(order, vals, color=[COLORS[variant(n)] for n in order])
        for i, v in enumerate(vals):
            a.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
        a.set_xlim(0, max(vals) * 1.2)
        a.set_title(t)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Основний експеримент
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["credit", "bankruptcy"], default="credit",
                    help="credit: UCI Default of Credit Card Clients; "
                         "bankruptcy: UCI Taiwanese Bankruptcy Prediction")
    ap.add_argument("--data", type=Path, default=None,
                    help="шлях до CSV (за замовчуванням credit_default.csv або bankruptcy.csv)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-imbalance", action="store_true",
                    help="пропустити додатковий експеримент з різним рівнем дисбалансу")
    args = ap.parse_args()

    # На Windows консоль часто має кодування cp1251, яке не вміє друкувати Δ, ≥, ± тощо.
    # Примусово виводимо в UTF-8, щоб скрипт не падав наприкінці розрахунків.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)

    configure(args.dataset)
    data_path = args.data or Path("bankruptcy.csv" if args.dataset == "bankruptcy" else "credit_default.csv")
    df = clean(load_bankruptcy(data_path) if args.dataset == "bankruptcy" else load_data(data_path))
    X, y = df[NUM_COLS + CAT_COLS], df["default"].to_numpy()
    print(f"Датасет: {args.dataset}; {len(df)} рядків, {len(NUM_COLS) + len(CAT_COLS)} ознак; "
          f"частка позитивного класу ({POS_NAME}) {y.mean():.2%}")
    plot_eda(df, args.out / "fig_eda.png")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    print(f"train: {len(y_tr)} (дефолтів {y_tr.mean():.2%}); test: {len(y_te)} (дефолтів {y_te.mean():.2%})")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    models = build_models()
    cv_rows, test_probs, thresholds = [], {}, {}

    for name, pipe in models.items():
        print(f"\n== {name} ==")
        oof = np.zeros(len(y_tr))
        for k, (a, b) in enumerate(cv.split(X_tr, y_tr)):
            m = clone(pipe).fit(X_tr.iloc[a], y_tr[a])
            p = m.predict_proba(X_tr.iloc[b])[:, 1]
            oof[b] = p
            cv_rows.append({"model": name, "fold": k, **compute_metrics(y_tr[b], p)})
        thresholds[name] = best_threshold(y_tr, oof)   # лише за train (out-of-fold)
        final = clone(pipe).fit(X_tr, y_tr)
        test_probs[name] = final.predict_proba(X_te)[:, 1]
        print(f"   поріг (макс. F1 за OOF): {thresholds[name]:.3f}")

    # --- таблиці -------------------------------------------------------------
    cv_df = pd.DataFrame(cv_rows)
    cv_summary = cv_df.groupby("model")[METRIC_KEYS].agg(["mean", "std"]).loc[MODEL_NAMES]
    cv_summary.to_csv(args.out / "cv_summary.csv")

    test_05 = pd.DataFrame({n: compute_metrics(y_te, test_probs[n]) for n in MODEL_NAMES}).T
    test_05.to_csv(args.out / "test_metrics_thr0.5.csv")
    test_tuned = pd.DataFrame(
        {n: {"threshold": thresholds[n], **compute_metrics(y_te, test_probs[n], thresholds[n])}
         for n in MODEL_NAMES}
    ).T
    test_tuned.to_csv(args.out / "test_metrics_tuned_threshold.csv")

    boot = {}
    for fam in ("LR", "RF"):
        b = paired_bootstrap(y_te, test_probs[f"{fam} baseline"], test_probs[f"{fam} + SMOTE"])
        b.to_csv(args.out / f"bootstrap_{fam}_smote_minus_baseline.csv", index=False)
        boot[fam] = b.set_index("metric")

    # --- графіки ---------------------------------------------------------------
    plot_pr(y_te, test_probs, args.out / "fig_pr_curves.png")
    plot_confusion(y_te, test_probs, args.out / "fig_confusion.png")
    plot_metrics(test_05, args.out / "fig_metrics.png")

    imb_summary = None
    if not args.no_imbalance:
        print("\n== Додатковий експеримент: різний рівень дисбалансу у train ==", flush=True)
        imb = run_imbalance_experiment(X_tr, y_tr, X_te, y_te, test_05)
        imb.to_csv(args.out / "imbalance_raw.csv", index=False)
        imb_summary = (imb.groupby(["prevalence", "model"])[["recall", "precision", "f1", "pr_auc"]]
                       .agg(["mean", "std"]).sort_index(ascending=[False, True]))
        imb_summary.to_csv(args.out / "imbalance_summary.csv")
        plot_imbalance(imb, args.out / "fig_imbalance.png")

    # --- критерій успіху -----------------------------------------------------
    d_rec = test_05.loc["LR + SMOTE", "recall"] - test_05.loc["LR baseline", "recall"]
    d_pr = test_05.loc["LR + SMOTE", "pr_auc"] - test_05.loc["LR baseline", "pr_auc"]
    met = bool(d_rec >= MIN_RECALL_GAIN and d_pr >= -MAX_PRAUC_DROP)

    pd.set_option("display.width", 200)
    print("\n=== Крос-валідація на train (5 фолдів, поріг 0.5; середнє ± std) ===")
    print(cv_summary.round(3).to_string())
    print("\n=== Тест, поріг 0.5 ===")
    print(test_05.round(3).to_string())
    print("\n=== Тест, поріг підібраний на train (макс. F1 за OOF) ===")
    print(test_tuned.round(3).to_string())
    for fam in ("LR", "RF"):
        print(f"\n=== Bootstrap: {fam} + SMOTE мінус {fam} baseline (95% ДІ) ===")
        print(boot[fam].round(4).to_string())
    if imb_summary is not None:
        print("\n=== Різний рівень дисбалансу у train (тест, поріг 0.5; середнє ± std за повторами) ===")
        print(imb_summary.round(3).to_string())
    print("\n=== Критерій успіху (LR baseline -> LR + SMOTE, тест, поріг 0.5) ===")
    print(f"ΔRecall = {d_rec:+.3f} (потрібно ≥ {MIN_RECALL_GAIN:+.2f}); "
          f"ΔPR-AUC = {d_pr:+.3f} (потрібно ≥ {-MAX_PRAUC_DROP:+.2f})")
    print("Критерій виконано." if met else "Критерій НЕ виконано.")

    summary = {
        "dataset": args.dataset,
        "n_features": len(NUM_COLS) + len(CAT_COLS),
        "seed": SEED,
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                     "imblearn": imblearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "thresholds_tuned": thresholds,
        "success_criterion": {"delta_recall": float(d_rec), "delta_pr_auc": float(d_pr),
                              "min_recall_gain": MIN_RECALL_GAIN,
                              "max_pr_auc_drop": MAX_PRAUC_DROP, "met": met},
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nУсі таблиці та графіки збережено в: {args.out.resolve()}")


if __name__ == "__main__":
    main()
