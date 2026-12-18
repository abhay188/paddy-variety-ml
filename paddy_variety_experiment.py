"""Pre-harvest paddy Variety classification (From Data To Model 2026-2027).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42
HERE = Path(__file__).resolve().parent
DATA = HERE / "paddydataset.csv"
if (HERE / "paddydataset.csv").exists():
    DATA = HERE / "paddydataset.csv"
else:
    DATA = HERE.parent / "paddydataset.csv"


POST_HARVEST = ["Trash(in bundles)", "Paddy yield(in Kg)"]
INDEP_COLS = ["Hectares", "Agriblock", "Soil Types", "Nursery"]
DEPTHS = [2, 3, 4, 5, 6, 8, None]
CLASSES = ["CO_43", "delux ponni", "ponmani"]
N_TREES = 200


df = pd.read_csv(DATA)
df.columns = df.columns.str.strip()
results = {}

agro_cols = [
    "Seedrate(in Kg)", "LP_Mainfield(in Tonnes)", "Nursery area (Cents)", "LP_nurseryarea(in Tonnes)",
    "DAP_20days", "Weed28D_thiobencarb", "Urea_40Days", "Potassh_50Days", "Micronutrients_70Days", "Pest_60Day(in ml)",
]
weather_cols = [c for c in df.columns if any(k in c for k in ["Rain", "AI(", "temp", "Wind", "Humidity"])]
assert len(agro_cols) == 10 and len(weather_cols) == 28, (len(agro_cols), len(weather_cols))

ratio_unique = {c: int((df[c] / df["Hectares"]).round(6).nunique()) for c in agro_cols}
weather_max_per_block = {c: int(df.groupby("Agriblock")[c].nunique().max()) for c in weather_cols}
trash_ratio = (df["Trash(in bundles)"] / df["Hectares"]).round(6)
trash_map = {"ponmani": 100.0, "CO_43": 90.0, "delux ponni": 80.0}
trash_match = int((trash_ratio == df["Variety"].map(trash_map)).sum())

n_raw = len(df)
n_dup = int(df.duplicated().sum())
results["audit"] = {
    "n_raw": n_raw,
    "n_columns": int(df.shape[1]),
    "missing_values": int(df.isna().sum().sum()),
    "exact_duplicate_rows": n_dup,
    "agro_cols_unique_ratio_to_hectares": ratio_unique,
    "all_agro_cols_exact_multiple_of_hectares": all(v == 1 for v in ratio_unique.values()),
    "weather_max_unique_values_per_agriblock": weather_max_per_block,
    "all_weather_cols_constant_within_agriblock": all(v == 1 for v in weather_max_per_block.values()),
    "trash_per_hectare_encodes_variety_rows": trash_match,
    "variety_counts_raw": df["Variety"].value_counts().to_dict(),
}
assert results["audit"]["missing_values"] == 0

def one_hot_aligned(Xtr, Xte):
    a = pd.get_dummies(Xtr, drop_first=False, dtype=float)
    b = pd.get_dummies(Xte, drop_first=False, dtype=float).reindex(columns=a.columns, fill_value=0.0)
    return a, b


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
    }


def majority_predict(y_train, n):
    maj = y_train.value_counts().idxmax()
    return np.full(n, maj, dtype=object)


def cv_rf(X, y, depth):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, va in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=N_TREES, max_depth=depth, random_state=SEED)
        clf.fit(X.iloc[tr], y.iloc[tr])
        pred = clf.predict(X.iloc[va])
        accs.append(accuracy_score(y.iloc[va], pred))
        f1s.append(f1_score(y.iloc[va], pred, average="macro"))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), float(np.std(f1s))


def cv_lr(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, va in skf.split(X, y):
        scaler = MinMaxScaler()
        Xtr = scaler.fit_transform(X.iloc[tr])  # fit on this fold's training part only
        Xva = scaler.transform(X.iloc[va])
        clf = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, y.iloc[tr])
        pred = clf.predict(Xva)
        accs.append(accuracy_score(y.iloc[va], pred))
        f1s.append(f1_score(y.iloc[va], pred, average="macro"))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), float(np.std(f1s))


def cv_majority(y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, va in skf.split(np.zeros(len(y)), y):
        pred = majority_predict(y.iloc[tr], len(va))
        accs.append(accuracy_score(y.iloc[va], pred))
        f1s.append(f1_score(y.iloc[va], pred, average="macro", labels=CLASSES, zero_division=0))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), float(np.std(f1s))


def run_models(data, keep_artifacts=False):
    """Split, tune RF depth by 5-fold CV, fit RF / LR / majority baseline on the 4 independent features."""
    y = data["Variety"]
    X_full = data.drop(columns=["Variety"] + POST_HARVEST)
    assert not any(c in X_full.columns for c in POST_HARVEST)
    Xf_tr, Xf_te, y_tr, y_te = train_test_split(X_full, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_te = one_hot_aligned(Xf_tr[INDEP_COLS], Xf_te[INDEP_COLS])
    out = {"n_rows": int(len(data)), "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
           "n_features_after_one_hot": int(X_tr.shape[1]), "feature_names": list(X_tr.columns)}

    out["majority"] = {
        "majority_class": str(y_tr.value_counts().idxmax()),
        "train": metrics(y_tr, majority_predict(y_tr, len(y_tr))),
        "test": metrics(y_te, majority_predict(y_tr, len(y_te))),
        "cv": dict(zip(["acc_mean", "acc_std", "f1_mean", "f1_std"], cv_majority(y_tr))),
    }

    # random forest: tune depth with explicit 5-fold CV on train
    table = {}
    for d in DEPTHS:
        am, asd, fm, fsd = cv_rf(X_tr, y_tr, d)
        table[str(d)] = {"acc_mean": am, "acc_std": asd, "f1_mean": fm, "f1_std": fsd}
    best_key = max(table, key=lambda k: table[k]["f1_mean"])
    best_depth = None if best_key == "None" else int(best_key)
    rf = RandomForestClassifier(n_estimators=N_TREES, max_depth=best_depth, random_state=SEED).fit(X_tr, y_tr)
    rf_pred_te = rf.predict(X_te)
    out["rf_tuned"] = {
        "cv_table": table, "best_max_depth": best_depth, "cv": table[best_key],
        "train": metrics(y_tr, rf.predict(X_tr)), "test": metrics(y_te, rf_pred_te),
        "feature_importances": dict(sorted(zip(X_tr.columns, map(float, rf.feature_importances_)), key=lambda t: -t[1])),
    }
    rf_full = RandomForestClassifier(n_estimators=N_TREES, max_depth=None, random_state=SEED).fit(X_tr, y_tr)
    out["rf_unconstrained"] = {
        "cv": table["None"],
        "train": metrics(y_tr, rf_full.predict(X_tr)), "test": metrics(y_te, rf_full.predict(X_te)),
    }

    # logistic regression with manual MinMaxScaler fit on train only
    scaler = MinMaxScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_te = scaler.transform(X_te)
    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xs_tr, y_tr)
    lr_pred_te = lr.predict(Xs_te)
    out["logreg"] = {
        "cv": dict(zip(["acc_mean", "acc_std", "f1_mean", "f1_std"], cv_lr(X_tr, y_tr))),
        "train": metrics(y_tr, lr.predict(Xs_tr)), "test": metrics(y_te, lr_pred_te),
        "coef_abs_max": {str(c): float(np.abs(lr.coef_[i]).max()) for i, c in enumerate(lr.classes_)},
        "coef_hectares": {str(c): float(lr.coef_[i][list(X_tr.columns).index("Hectares")]) for i, c in enumerate(lr.classes_)},
    }
    if keep_artifacts:
        return out, dict(Xf_tr=Xf_tr, Xf_te=Xf_te, y_tr=y_tr, y_te=y_te)
    return out


#  deduplicated main experiment
df_dedup = df.drop_duplicates().reset_index(drop=True)
assert len(df_dedup) == n_raw - n_dup
results["audit"]["n_dedup"] = int(len(df_dedup))
results["audit"]["variety_counts_dedup"] = df_dedup["Variety"].value_counts().to_dict()
results["audit"]["variety_share_dedup"] = df_dedup["Variety"].value_counts(normalize=True).round(4).to_dict()
results["audit"]["variety_share_by_agriblock_dedup"] = (
    pd.crosstab(df_dedup["Agriblock"], df_dedup["Variety"], normalize="index").round(4).to_dict("index")
)

# empirical in-sample memorization ceiling: majority Variety in each (Hectares, Agriblock, Soil, Nursery) cell
cell = df_dedup.groupby(INDEP_COLS)["Variety"].agg(lambda s: s.value_counts().iloc[0])
results["audit"]["empirical_in_sample_memorization_ceiling"] = {
    "n_cells": int(len(cell)),
    "dedup_accuracy": float(cell.sum() / len(df_dedup)),
}
cell_raw = df.groupby(INDEP_COLS)["Variety"].agg(lambda s: s.value_counts().iloc[0])
results["audit"]["empirical_in_sample_memorization_ceiling"]["raw_accuracy"] = float(cell_raw.sum() / len(df))

main, art = run_models(df_dedup, keep_artifacts=True)
results["dedup"] = main
Xf_tr, Xf_te, y_tr, y_te = art["Xf_tr"], art["Xf_te"], art["y_tr"], art["y_te"]

# diagnostic PCA on all 42 pre-harvest features (train only)
A_tr, _ = one_hot_aligned(Xf_tr, Xf_te)
binary_cols = [c for c in A_tr.columns if set(A_tr[c].unique()) <= {0.0, 1.0}]
numeric_cols = [c for c in A_tr.columns if c not in binary_cols]
A_scaled = A_tr.copy()
mm = MinMaxScaler().fit(A_tr[numeric_cols])  # binary dummies stay in {0,1}
A_scaled[numeric_cols] = mm.transform(A_tr[numeric_cols])
pca = PCA().fit(A_scaled.values)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
eig = pca.explained_variance_
results["pca"] = {
    "n_original_columns": 42,
    "n_columns_after_one_hot": int(A_tr.shape[1]),
    "n_numeric_columns_minmax_scaled": len(numeric_cols),
    "n_binary_columns_untouched": len(binary_cols),
    "explained_variance_ratio": [float(v) for v in evr],
    "cumulative_explained_variance": [float(v) for v in cum],
    "components_for_95pct": int(np.searchsorted(cum, 0.95) + 1),
    "components_for_99pct": int(np.searchsorted(cum, 0.99) + 1),
    "components_for_99_99pct": int(np.searchsorted(cum, 0.9999) + 1),
    "numerical_rank_eig_gt_1e-10": int((eig > 1e-10).sum()),
    "matrix_rank_of_centered_matrix": int(np.linalg.matrix_rank(A_scaled.values - A_scaled.values.mean(0))),
    "note": "Exact ratio and group-by cardinality checks in 'audit' prove the 38 columns are redundant; PCA only visualises the low rank.",
}

# raw (undeduplicated) sensitivity check
raw = run_models(df)
results["raw_sensitivity"] = {
    "n_rows": raw["n_rows"],
    "rf_best_max_depth": raw["rf_tuned"]["best_max_depth"],
    "test_macro_f1": {"majority": raw["majority"]["test"]["macro_f1"], "logreg": raw["logreg"]["test"]["macro_f1"], "rf_tuned": raw["rf_tuned"]["test"]["macro_f1"]},
    "test_accuracy": {"majority": raw["majority"]["test"]["accuracy"], "logreg": raw["logreg"]["test"]["accuracy"], "rf_tuned": raw["rf_tuned"]["test"]["accuracy"]},
    "dedup_test_macro_f1": {"majority": main["majority"]["test"]["macro_f1"], "logreg": main["logreg"]["test"]["macro_f1"], "rf_tuned": main["rf_tuned"]["test"]["macro_f1"]},
}

with open(HERE / "results" / "metrics_summary.json", "w") as f:
    json.dump(results, f, indent=2, sort_keys=True)

# figures
OKABE = {"CO_43": "#0072B2", "delux ponni": "#E69F00", "ponmani": "#009E73"}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})

# figure 1
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
share = pd.crosstab(df_dedup["Agriblock"], df_dedup["Variety"], normalize="index")[CLASSES]
counts = df_dedup["Agriblock"].value_counts()
share = share.loc[counts.sort_values().index]
left = np.zeros(len(share))
for c in CLASSES:
    ax.barh(range(len(share)), share[c].values, left=left, color=OKABE[c], label=c, edgecolor="white", linewidth=0.4)
    left += share[c].values
ax.set_yticks(range(len(share)))
ax.set_yticklabels([f"{b} (n={counts[b]})" for b in share.index])
ax.set_xlabel("Share of farms")
ax.set_xlim(0, 1)
ax.set_title("(a) Variety share per Agriblock")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
ax = axes[1]
k = 12
ax.bar(range(1, k + 1), evr[:k], color="#56B4E9", label="Per component")
ax.plot(range(1, k + 1), cum[:k], "o-", color="#D55E00", ms=3, lw=1, label="Cumulative")
n99 = results["pca"]["components_for_99pct"]
ax.axvline(n99, color="gray", ls="--", lw=0.8)
ax.text(n99 + 0.25, 0.72, f"{n99} PCs reach\n{cum[n99 - 1] * 100:.2f}%", fontsize=6)
ax.set_xlabel("Principal component")
ax.set_ylabel("Explained variance ratio")
ax.set_ylim(0, 1.02)
ax.set_xticks(range(1, k + 1))
ax.set_title("(b) PCA on 42 pre-harvest features (train)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig1_eda_and_pca.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# figure 2
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.25]})
short = ["CO_43", "delux", "ponm."]


def draw_cm(ax, cm, title):
    cm = np.array(cm)
    rown = cm / cm.sum(1, keepdims=True)
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{rown[i, j] * 100:.0f}%", ha="center", va="center", fontsize=6, color="white" if rown[i, j] > 0.6 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(short)
    ax.set_yticks(range(3)); ax.set_yticklabels(short)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)


bd = main["rf_tuned"]["best_max_depth"]
draw_cm(axes[0], main["rf_tuned"]["test"]["confusion_matrix"], f"(a) Random Forest (depth={bd})")
draw_cm(axes[1], main["logreg"]["test"]["confusion_matrix"], "(b) Logistic Regression")
ax = axes[2]
names = ["Majority", "LogReg", f"RF (depth={bd})"]
keys = ["majority", "logreg", "rf_tuned"]
if bd is not None:
    names.append("RF depth=None"); keys.append("rf_unconstrained")
x = np.arange(len(names)); w = 0.38
tr_f1 = [main[k]["train"]["macro_f1"] for k in keys]
te_f1 = [main[k]["test"]["macro_f1"] for k in keys]
ax.bar(x - w / 2, tr_f1, w, color="#56B4E9", label="Train")
ax.bar(x + w / 2, te_f1, w, color="#D55E00", label="Test")
for xi, v in zip(x - w / 2, tr_f1): ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.5)
for xi, v in zip(x + w / 2, te_f1): ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
ax.set_ylabel("Macro F1"); ax.set_ylim(0, max(tr_f1 + te_f1) + 0.12)
ax.set_title("(c) Train vs. test Macro F1")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig2_results_cm_and_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(json.dumps({
    "audit": {k: results["audit"][k] for k in ["n_raw", "n_dedup", "missing_values", "exact_duplicate_rows", "all_agro_cols_exact_multiple_of_hectares", "all_weather_cols_constant_within_agriblock", "trash_per_hectare_encodes_variety_rows", "empirical_in_sample_memorization_ceiling"]},
    "pca": {k: v for k, v in results["pca"].items() if k not in ("explained_variance_ratio", "cumulative_explained_variance")},
    "pca_cum_first10": [round(v, 5) for v in results["pca"]["cumulative_explained_variance"][:10]],
    "rf_cv": main["rf_tuned"]["cv_table"], "best_depth": bd,
    "test": {k: (main[k]["test"]["accuracy"], main[k]["test"]["macro_f1"]) for k in ["majority", "logreg", "rf_tuned", "rf_unconstrained"]},
    "train": {k: (main[k]["train"]["accuracy"], main[k]["train"]["macro_f1"]) for k in ["majority", "logreg", "rf_tuned", "rf_unconstrained"]},
    "cv": {k: main[k]["cv"] for k in ["majority", "logreg"]},
    "raw_sensitivity": results["raw_sensitivity"],
}, indent=1, default=str))
