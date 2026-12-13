"""Shared inference + explanation logic for the Steam traction app.

Loads the saved model and explainers (never retrains) and reproduces the
`explain_row()` logic of notebooks/4_explainers.ipynb so the app and the
evaluation give identical numbers.
"""
from __future__ import annotations

import contextlib
import io
import json
import os

import cloudpickle
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42

# Features grouped for the input form; everything else is numeric.
BINARY_PREFIXES = ("genre: ", "category: ")
BINARY_NAMES = ("Mac", "Linux", "has website", "has support email")
FLOAT_FEATURES = ("price",)


def P(*parts):
    return os.path.join(ROOT, *parts)


def is_binary(f: str) -> bool:
    return f in BINARY_NAMES or f.startswith(BINARY_PREFIXES)


# ----------------------------------------------------------------------------- loading
def load_artifacts(root: str = ROOT) -> dict:
    """Load every saved artifact the app needs. Nothing is fitted here."""
    a = lambda *p: os.path.join(root, "artifacts", *p)
    with open(a("lime_explainer.pkl"), "rb") as f:
        lime_explainer = cloudpickle.load(f)
    return {
        "model": joblib.load(a("final_model.joblib")),
        "shap_explainer": joblib.load(a("shap_explainer.joblib")),
        "lime_explainer": lime_explainer,
        "features": json.load(open(a("feature_names.json"))),
        "ranges": json.load(open(a("feature_ranges.json"))),
        "config": json.load(open(a("explainer_config.json"))),
        "meta": json.load(open(a("meta.json"))),
    }


def load_examples(root: str = ROOT) -> dict:
    """Six test-set games used in Notebook 4's case analysis, with their real names.

    Names are aligned to cleaned.parquet by row position (appid_name.parquet was saved
    with reset_index, so its index does not match cleaned.parquet's index).
    """
    df = pd.read_parquet(os.path.join(root, "data", "cleaned.parquet"))
    names = pd.read_parquet(os.path.join(root, "data", "appid_name.parquet"))["Name"].values
    test_idx = json.load(open(os.path.join(root, "artifacts", "split_indices.json")))["test"]
    cases = [  # (test position, short label) — the cases discussed in Notebook 4
        (5294, "LIME and SHAP agree"), (11438, "low LIME fidelity"), (14223, "LIME and SHAP disagree"),
        (7488, "clear SHAP explanation"), (10302, "model's confident mistake"), (3115, "borderline prediction"),
    ]
    out = {}
    for pos, label in cases:
        lab = test_idx[pos]
        row = df.loc[lab]
        name = str(names[df.index.get_loc(lab)])
        out[f"{name} — {label}"] = {
            "values": row.drop("target").to_dict(),
            "actual": "had traction" if row["target"] == 1 else "no traction",
        }
    return out


# ----------------------------------------------------------------------------- validation
def validate(values: dict, ranges: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block the prediction; warnings flag inputs
    outside the training data (a simple drift guard)."""
    errors, warnings = [], []
    for f, v in values.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"'{f}' is missing.")
        elif v < 0:
            errors.append(f"'{f}' cannot be negative.")
    if errors:
        return errors, warnings

    if not 1 <= values["release month"] <= 12:
        errors.append("Release month must be between 1 and 12.")
    if values["number of full-audio languages"] > values["number of supported languages"]:
        errors.append("Full-audio languages cannot exceed supported languages.")
    ticked_genres = sum(values[f] for f in values if f.startswith("genre: "))
    if ticked_genres > values["number of genres"]:
        errors.append(f"You ticked {ticked_genres:g} genres but 'number of genres' is {values['number of genres']:g}.")
    ticked_cats = sum(values[f] for f in values if f.startswith("category: "))
    if ticked_cats > values["number of categories"]:
        errors.append(f"You ticked {ticked_cats:g} categories but 'number of categories' is {values['number of categories']:g}.")

    for f, (lo, hi) in ranges.items():
        if f in values and not is_binary(f) and not lo <= values[f] <= hi:
            warnings.append(f"'{f}' = {values[f]:g} is outside the training range ({lo:g}–{hi:g}).")
    return errors, warnings


# ----------------------------------------------------------------------------- explanations
def predict_proba(art: dict, rows) -> np.ndarray:
    F = art["features"]
    rows = pd.DataFrame(rows, columns=F) if not isinstance(rows, pd.DataFrame) else rows
    return art["model"].predict_proba(rows[F])


def explain_row(art: dict, row_df: pd.DataFrame, seed: int = SEED) -> dict:
    """Same logic and outputs as explain_row() in Notebook 4 (probability scale)."""
    F = art["features"]
    row_df = row_df[F].astype(float)
    prob = float(predict_proba(art, row_df)[0, 1])

    # SHAP
    ex = art["shap_explainer"]
    with contextlib.redirect_stderr(io.StringIO()):
        sv = ex.shap_values(row_df)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv).reshape(len(F))
    b = np.atleast_1d(ex.expected_value)
    base = float(b[1] if len(b) > 1 else b[0])
    shap_contrib = {F[i]: float(sv[i]) for i in range(len(F))}
    shap_top3 = sorted(shap_contrib, key=lambda k: abs(shap_contrib[k]), reverse=True)[:3]

    # LIME
    le = art["lime_explainer"]
    # reset all three of LIME's random generators so the result matches Notebook 4 exactly
    rs = check_random_state(seed)
    le.random_state = le.discretizer.random_state = le.base.random_state = rs
    exp = le.explain_instance(row_df.values[0], lambda X: predict_proba(art, X),
                              num_features=len(F), num_samples=art["config"]["lime"]["num_samples"])
    pairs = exp.as_map()[1]
    lime_contrib = {F[i]: float(w) for i, w in pairs}
    # human-readable condition per feature, e.g. 'number of developers <= 1.00' (as_list has as_map's order)
    lime_rules = {F[i]: rule for (i, _), (rule, _) in zip(pairs, exp.as_list(label=1))}
    lime_top3 = sorted(lime_contrib, key=lambda k: abs(lime_contrib[k]), reverse=True)[:3]

    shared = set(shap_top3) & set(lime_top3)
    return {
        "prob_traction": prob, "pred_class": int(prob >= 0.5), "output_scale": "probability",
        "shap_baseline": base, "shap_reconstructed": base + float(sv.sum()),
        "shap_recon_error": abs(base + float(sv.sum()) - prob),
        "shap_contrib": shap_contrib, "shap_top3": shap_top3,
        "lime_r2": float(exp.score), "lime_local_pred": float(exp.local_pred[0]),
        "lime_contrib": lime_contrib, "lime_rules": lime_rules, "lime_top3": lime_top3,
        "top3_agreement": len(shared) / 3,
        "shared_top3": sorted(shared),
        "directional_agreement": (float(np.mean([np.sign(shap_contrib[f]) == np.sign(lime_contrib[f])
                                                  for f in shared])) if shared else None),
    }


# ----------------------------------------------------------------------------- plain language
def fmt_value(f: str, v: float) -> str:
    if is_binary(f):
        return "yes" if v >= 0.5 else "no"
    if f == "price":
        return f"${v:,.2f}"
    if f in ("release year", "release month"):
        return f"{v:.0f}"
    return f"{v:,.0f}"


def plain_language(r: dict, values: dict) -> str:
    pct = lambda x: f"{100 * x:.0f}%"
    pts = lambda x: f"{100 * abs(x):.1f} percentage points"
    c = r["shap_contrib"]
    ups = [f for f in sorted(c, key=c.get, reverse=True) if c[f] > 0.005][:3]
    downs = [f for f in sorted(c, key=c.get) if c[f] < -0.005][:3]
    verdict = "likely to gain traction" if r["pred_class"] else "unlikely to gain traction"
    lines = [
        f"The model estimates a **{pct(r['prob_traction'])} chance** that this game gains traction "
        f"(at least 20 Steam reviews), so it predicts the game is **{verdict}**. "
        f"An average game in our data has about {pct(r['shap_baseline'])}."
    ]
    if ups:
        lines.append("**What raises the chance:** " + "; ".join(
            f"{f} = {fmt_value(f, values[f])} (+{pts(c[f])})" for f in ups) + ".")
    if downs:
        lines.append("**What lowers the chance:** " + "; ".join(
            f"{f} = {fmt_value(f, values[f])} (−{pts(c[f])})" for f in downs) + ".")
    n = len(r["shared_top3"])
    lines.append(
        f"A second method (LIME) names {n} of the same 3 most important features"
        + (f" ({', '.join(r['shared_top3'])})" if n else "")
        + ". When the two disagree, trust the SHAP figures above: our evaluation found SHAP's top features "
          "move the prediction about 3× more than LIME's."
    )
    if 0.4 <= r["prob_traction"] <= 0.6:
        lines.append("⚠️ This prediction is **close to 50/50**, so small changes could flip it.")
    return "\n\n".join(lines)


LIMITATIONS = """
- **These are reasons the model uses, not causes.** For example, older release years raise the chance partly because
  older games have had longer to collect reviews, not because being old makes a game better.
- **The model is right about 78% of the time** (test accuracy 0.78, ROC-AUC 0.85), so roughly 1 game in 5 is misjudged.
  Explanations describe the model's reasoning even when that reasoning is wrong.
- **"Traction" means at least 20 reviews**, a rough stand-in for how many people played, not sales or quality.
- **LIME is an approximation.** It fits a straight line around this one game; its fit (R²) is usually only about 0.6,
  and it over-weights *number of developers* because of how it groups that count into ranges.
- **SHAP depends on a reference sample** of 150 typical games. Small changes in it can swap features with nearly equal
  importance, so read ranks beyond the top 2–3 loosely.
- **The model only knows Steam games released 2018–2024** and the 31 listed features; marketing, reviews, streamers and
  game quality are not included. Inputs outside the training ranges are flagged above.
"""


# ----------------------------------------------------------------------------- charts
def shap_waterfall(r: dict, values: dict, k: int = 10):
    c = r["shap_contrib"]
    order = sorted(c, key=lambda f: abs(c[f]), reverse=True)
    shown, rest = order[:k], sum(c[f] for f in order[k:])
    labels = [f"{f} = {fmt_value(f, values[f])}" for f in shown] + [f"{len(order) - k} other features"]
    vals = [c[f] for f in shown] + [rest]
    path = r["shap_baseline"] + np.concatenate([[0], np.cumsum(vals)])
    lo, hi = path.min(), path.max()
    pad = 0.2 * (hi - lo) + 1e-3
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.4))
    start = r["shap_baseline"]
    for y, v in enumerate(vals):
        ax.barh(y, v, left=start, color="#d62728" if v > 0 else "#1f77b4")
        ax.text(start + v, y, f" {v:+.3f} ", va="center", ha="left" if v > 0 else "right", fontsize=8)
        start += v
    ax.axvline(r["shap_baseline"], c="grey", ls="--", lw=0.8)
    ax.axvline(r["prob_traction"], c="k", lw=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"P(traction): baseline {r['shap_baseline']:.3f} (dashed) → prediction {r['prob_traction']:.3f} (solid)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def lime_bars(r: dict, k: int = 10):
    c, rule_of = r["lime_contrib"], r["lime_rules"]
    order = sorted(c, key=lambda f: abs(c[f]), reverse=True)[:k]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 1.2))
    ax.barh(range(len(order)), [c[f] for f in order],
            color=["#d62728" if c[f] > 0 else "#1f77b4" for f in order])
    for y, f in enumerate(order):
        ax.text(c[f], y, f" {c[f]:+.3f} ", va="center", ha="left" if c[f] > 0 else "right", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([rule_of[f] for f in order], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, c="k", lw=0.6)
    lim = max(abs(c[f]) for f in order) * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("LIME weight (change in P(traction) for this feature's condition)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
