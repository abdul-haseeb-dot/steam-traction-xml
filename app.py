"""Steam traction predictor with LIME + SHAP explanations.

Run locally:  streamlit run app.py
Loads saved artifacts only (artifacts/); the model is never retrained here.
"""
import pandas as pd
import streamlit as st

import xai_core as xc

st.set_page_config(page_title="Steam Traction Explainer", page_icon="🎮", layout="wide")


@st.cache_resource(show_spinner="Loading model and explainers…")
def get_artifacts():
    return xc.load_artifacts()


@st.cache_data(show_spinner=False)
def get_examples():
    try:
        return xc.load_examples()
    except Exception:          # data/ not shipped: the app still works without examples
        return {}


@st.cache_data(show_spinner=False, max_entries=64)
def explain(values_items: tuple):
    values = dict(values_items)
    row = pd.DataFrame([values])[ART["features"]]
    return xc.explain_row(ART, row)


ART = get_artifacts()
FEATURES = ART["features"]
RANGES = ART["ranges"]
EXAMPLES = get_examples()

DEFAULTS = {f: 0 for f in FEATURES}
DEFAULTS.update({"price": 4.99, "release year": 2021, "release month": 6, "description length": 1500,
                 "number of screenshots": 8, "number of developers": 1, "number of supported languages": 1,
                 "number of categories": 1, "number of genres": 2, "category: Single-player": 1,
                 "genre: Indie": 1, "genre: Casual": 1})
KEY = lambda f: f"in::{f}"

for f in FEATURES:                                   # initialise widget state once
    st.session_state.setdefault(KEY(f), bool(DEFAULTS[f]) if xc.is_binary(f) else DEFAULTS[f])


def load_example():
    name = st.session_state["example"]
    vals = EXAMPLES[name]["values"] if name in EXAMPLES else DEFAULTS
    for f in FEATURES:
        v = vals[f]
        st.session_state[KEY(f)] = (bool(v) if xc.is_binary(f)
                                    else float(v) if f in xc.FLOAT_FEATURES else int(round(v)))
    st.session_state.pop("result", None)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Try an example")
    st.selectbox("Load a real game from the test set", ["— my own game —", *EXAMPLES],
                 key="example", on_change=load_example)
    if st.session_state.get("example") in EXAMPLES:
        st.caption(f"Actual outcome: **{EXAMPLES[st.session_state['example']]['actual']}**")
    st.divider()
    st.subheader("About the model")
    st.markdown(
        f"- Model: **{ART['meta']['final_model']}** (tuned by grid search, 5-fold CV)\n"
        "- Test ROC-AUC **0.850**, accuracy **0.782**, F1 **0.664**\n"
        "- Trained on Steam games released **2018–2024**\n"
        "- **Traction** = at least 20 user reviews\n"
        "- Outputs are on the **probability** scale")

# ----------------------------------------------------------------------------- input form
st.title("🎮 Will this Steam game gain traction?")
st.write("Describe a game and the model predicts whether it will reach at least 20 Steam reviews, "
         "then explains the prediction with **SHAP** and **LIME**.")

num = lambda f, label=None, help=None, **kw: st.number_input(label or f.capitalize(), key=KEY(f), help=help, **kw)
chk = lambda f, label=None: st.checkbox(label or f.split(": ")[-1], key=KEY(f))

with st.form("game"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Basics")
        num("price", "Price (USD)", min_value=0.0, step=0.5, format="%.2f")
        num("release year", min_value=1997, max_value=2035, step=1)
        num("release month", min_value=1, max_value=12, step=1)
        num("required age", "Required age", min_value=0, max_value=21, step=1)
        st.subheader("Platforms & links")
        for f, lab in [("Mac", "Runs on Mac"), ("Linux", "Runs on Linux"),
                       ("has website", "Has a website"), ("has support email", "Has a support email")]:
            chk(f, lab)
    with c2:
        st.subheader("Content")
        num("DLC count", "DLC count", min_value=0, step=1)
        num("achievements", "Achievements", min_value=0, step=1)
        num("description length", "Description length (characters)", min_value=0, step=100)
        num("number of screenshots", "Number of screenshots", min_value=0, step=1)
        st.subheader("Team & languages")
        num("number of developers", "Number of developers (studios credited)", min_value=0, step=1)
        num("number of supported languages", "Supported languages", min_value=0, step=1)
        num("number of full-audio languages", "Full-audio languages", min_value=0, step=1)
    with c3:
        st.subheader("Genres")
        num("number of genres", "Total number of genres listed", min_value=0, step=1,
            help="Including genres not shown as checkboxes below.")
        g1, g2 = st.columns(2)
        genres = [f for f in FEATURES if f.startswith("genre: ")]
        for i, f in enumerate(genres):
            with (g1 if i % 2 == 0 else g2):
                chk(f)
        st.subheader("Steam categories")
        num("number of categories", "Total number of categories listed", min_value=0, step=1,
            help="Including categories not shown as checkboxes below.")
        for f in [f for f in FEATURES if f.startswith("category: ")]:
            chk(f)
    submitted = st.form_submit_button("Predict and explain", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------- predict
if submitted:
    values = {f: (1.0 if st.session_state[KEY(f)] else 0.0) if xc.is_binary(f) else float(st.session_state[KEY(f)])
              for f in FEATURES}
    errors, warnings = xc.validate(values, RANGES)
    if errors:
        st.session_state.pop("result", None)
        st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        with st.spinner("Explaining the prediction (LIME samples 5,000 variations)…"):
            st.session_state["result"] = (values, warnings, explain(tuple(sorted(values.items()))))

if "result" in st.session_state:
    values, warnings, r = st.session_state["result"]
    st.divider()
    if warnings:
        st.warning("**This game is unlike the data the model was trained on**, so treat the prediction with "
                   "extra caution:\n\n" + "\n".join(f"- {w}" for w in warnings))

    # --- prediction
    st.header("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("P(traction)", f"{r['prob_traction']:.1%}")
    m2.metric("P(no traction)", f"{1 - r['prob_traction']:.1%}")
    m3.metric("Predicted class", "Traction ✅" if r["pred_class"] else "No traction ❌", help="Threshold 0.5")
    st.progress(r["prob_traction"])

    st.subheader("In plain language")
    st.info(xc.plain_language(r, values))

    # --- explanations
    left, right = st.columns(2)
    with left:
        st.header("SHAP")
        st.caption("Each bar is how much one feature moves the probability, starting from the average game "
                   "(dashed line) and ending at this game's prediction (solid line). Red raises it, blue lowers it.")
        st.pyplot(xc.shap_waterfall(r, values), clear_figure=True)
        st.markdown("**SHAP diagnostics** (output scale: **probability**)")
        st.table(pd.DataFrame({"value": [f"{r['shap_baseline']:.4f}", f"{r['shap_reconstructed']:.4f}",
                                         f"{r['prob_traction']:.4f}", f"{r['shap_recon_error']:.2e}"]},
                              index=["Baseline (expected value)", "Baseline + Σ SHAP (reconstructed)",
                                     "Model output", "Absolute reconstruction error"]))
    with right:
        st.header("LIME")
        st.caption("LIME fits a straight line to the model around this game. Each bar is the weight of one "
                   "condition (as LIME groups the feature). Red raises the probability, blue lowers it.")
        st.pyplot(xc.lime_bars(r), clear_figure=True)
        st.markdown("**LIME diagnostics** (output scale: **probability**)")
        st.table(pd.DataFrame({"value": [f"{r['lime_r2']:.3f}", f"{r['prob_traction']:.4f}",
                                         f"{r['lime_local_pred']:.4f}"]},
                              index=["Local weighted fidelity (R²)", "Black-box model prediction",
                                     "LIME surrogate prediction"]))
        if r["lime_r2"] < 0.6:
            st.caption("⚠️ R² below 0.6: the straight line fits the model poorly here, so read LIME loosely.")

    # --- agreement
    st.header("Do the two methods agree?")
    a1, a2 = st.columns([1, 2])
    with a1:
        st.metric("Top-3 agreement", f"{r['top3_agreement']:.2f}",
                  help="Features in both top-3 lists (ranked by absolute importance) ÷ 3")
        st.metric("Directional agreement",
                  "n/a (no shared feature)" if r["directional_agreement"] is None else f"{r['directional_agreement']:.2f}",
                  help="Among shared top-3 features, the share where both methods give the same sign")
    with a2:
        sign = lambda v: "↑ raises" if v > 0 else "↓ lowers"
        st.table(pd.DataFrame({
            "SHAP top-3": [f"{f} ({sign(r['shap_contrib'][f])}, {r['shap_contrib'][f]:+.3f})" for f in r["shap_top3"]],
            "LIME top-3": [f"{f} ({sign(r['lime_contrib'][f])}, {r['lime_contrib'][f]:+.3f})" for f in r["lime_top3"]],
        }, index=[1, 2, 3]))
    st.caption("Both methods explain the same output (probability of traction) using the 31 original input "
               "features, so they can be compared directly.")

    with st.expander("Limitations of these explanations", expanded=True):
        st.markdown(xc.LIMITATIONS)
