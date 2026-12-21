import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Mushroom Classification | Bayesian ML",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data",
    "https://raw.githubusercontent.com/uci-ml-repo/ucimlrepo/main/datasets/mushroom/agaricus-lepiota.data",
    "https://raw.githubusercontent.com/amueller/introduction_to_ml_with_python/master/data/agaricus-lepiota.data",
]
LOCAL_DATA = "data/agaricus-lepiota.data"  # optional: put the file here for fully offline/stable deploys
COLUMNS = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat"
]

# Friendly labels for the category codes in the UCI dataset.
CATEGORY_NAMES = {
    "cap-shape": {"b": "Bell", "c": "Conical", "x": "Convex", "f": "Flat", "k": "Knobbed", "s": "Sunken"},
    "cap-surface": {"f": "Fibrous", "g": "Grooves", "y": "Scaly", "s": "Smooth"},
    "cap-color": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "r": "Green", "p": "Pink", "u": "Purple", "e": "Red", "w": "White", "y": "Yellow"},
    "bruises": {"t": "Yes", "f": "No"},
    "odor": {"a": "Almond", "l": "Anise", "c": "Creosote", "y": "Fishy", "f": "Foul", "m": "Musty", "n": "None", "p": "Pungent", "s": "Spicy"},
    "gill-attachment": {"a": "Attached", "d": "Descending", "f": "Free", "n": "Notched"},
    "gill-spacing": {"c": "Close", "w": "Crowded", "d": "Distant"},
    "gill-size": {"b": "Broad", "n": "Narrow"},
    "gill-color": {"k": "Black", "n": "Brown", "b": "Buff", "h": "Chocolate", "g": "Gray", "r": "Green", "o": "Orange", "p": "Pink", "u": "Purple", "e": "Red", "w": "White", "y": "Yellow"},
    "stalk-shape": {"e": "Enlarging", "t": "Tapering"},
    "stalk-root": {"b": "Bulbous", "c": "Club", "u": "Cup", "e": "Equal", "z": "Rhizomorphs", "r": "Rooted", "?": "Unknown"},
    "stalk-surface-above-ring": {"f": "Fibrous", "y": "Scaly", "k": "Silky", "s": "Smooth"},
    "stalk-surface-below-ring": {"f": "Fibrous", "y": "Scaly", "k": "Silky", "s": "Smooth"},
    "stalk-color-above-ring": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "o": "Orange", "p": "Pink", "e": "Red", "w": "White", "y": "Yellow"},
    "stalk-color-below-ring": {"n": "Brown", "b": "Buff", "c": "Cinnamon", "g": "Gray", "o": "Orange", "p": "Pink", "e": "Red", "w": "White", "y": "Yellow"},
    "veil-type": {"p": "Partial", "u": "Universal"},
    "veil-color": {"n": "Brown", "o": "Orange", "w": "White", "y": "Yellow"},
    "ring-number": {"n": "None", "o": "One", "t": "Two"},
    "ring-type": {"c": "Cobwebby", "e": "Evanescent", "f": "Flaring", "l": "Large", "n": "None", "p": "Pendant", "s": "Sheathing", "z": "Zone"},
    "spore-print-color": {"k": "Black", "n": "Brown", "b": "Buff", "h": "Chocolate", "r": "Green", "o": "Orange", "u": "Purple", "w": "White", "y": "Yellow"},
    "population": {"a": "Abundant", "c": "Clustered", "n": "Numerous", "s": "Scattered", "v": "Several", "y": "Solitary"},
    "habitat": {"g": "Grasses", "l": "Leaves", "m": "Meadows", "p": "Paths", "u": "Urban", "w": "Waste", "d": "Woods"},
}

# A restrained custom theme: navy navigation, violet accent and light content area.
st.markdown("""
<style>
:root { --ink:#202943; --muted:#68738a; --accent:#5146c8; --line:#e4e7f0; }
.stApp { background:#f5f6fb; color:var(--ink); }
.block-container { padding-top:1.5rem; padding-bottom:2rem; max-width:1500px; }
[data-testid="stSidebar"] { background:#202a43; }
[data-testid="stSidebar"] * { color:#f7f8fc !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d8deed !important; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:16px 18px; border-radius:12px; box-shadow:0 2px 8px rgba(31,43,70,.04); }
[data-testid="stMetricLabel"] { color:#66718a !important; }
[data-testid="stMetricValue"] { color:#202943 !important; font-weight:700; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.stButton > button, .stFormSubmitButton > button { background:#5146c8; color:white; border:0; border-radius:8px; min-height:42px; font-weight:600; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background:#4036ae; color:white; border:0; }
h1,h2,h3 { color:#202943; letter-spacing:-.02em; }
.small-note { color:#68738a; font-size:13px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading the UCI mushroom dataset...")
def load_data():
    import os
    sources = ([LOCAL_DATA] if os.path.exists(LOCAL_DATA) else []) + DATA_URLS
    last_error = None
    for src in sources:
        try:
            df = pd.read_csv(src, header=None, names=COLUMNS)
            if df.shape == (8124, 23):
                return df
        except Exception as exc:  # try the next source
            last_error = exc
    raise RuntimeError(f"Could not load the mushroom dataset from any source: {last_error}")

@st.cache_resource(show_spinner="Training the models on the selected training split...")
def train_models():
    df = load_data()
    X = df.drop(columns="class")
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:  # Compatibility with older scikit-learn versions
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
    X_train_enc = encoder.fit_transform(X_train)
    X_test_enc = encoder.transform(X_test)
    nb = BernoulliNB(alpha=1.0).fit(X_train_enc, y_train)
    tree = DecisionTreeClassifier(random_state=42).fit(X_train_enc, y_train)
    nb_pred = nb.predict(X_test_enc)
    tree_pred = tree.predict(X_test_enc)
    return df, X, y_test, encoder, nb, tree, X_test_enc, nb_pred, tree_pred

try:
    df, X, y_test, encoder, nb, tree, X_test_enc, nb_pred, tree_pred = train_models()
except Exception as exc:
    st.error("The dataset or models could not be loaded. Please check your internet connection and package installation.")
    st.exception(exc)
    st.stop()

nb_acc = accuracy_score(y_test, nb_pred)
tree_acc = accuracy_score(y_test, tree_pred)

with st.sidebar:
    st.markdown("## 🍄 Mushroom Classification")
    st.caption("Bayesian Methods in Machine Learning")
    st.divider()
    page = st.radio("Navigation", ["Overview", "Predict mushroom", "Results & analysis", "Model comparison", "About project"], label_visibility="collapsed")
    st.divider()
    st.caption("Group project · Academic demonstration")

# Header
head_left, head_right = st.columns([5, 1])
with head_left:
    st.title("Explainable Mushroom Classification")
    st.caption("Using Bernoulli Naive Bayes · UCI Mushroom dataset")
with head_right:
    st.markdown("<div style='text-align:right;padding-top:18px;color:#5146c8;font-weight:650'>AI / ML PROJECT</div>", unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Project overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Input features", f"{X.shape[1]}")
    c3.metric("Naive Bayes accuracy", f"{nb_acc:.2%}")
    c4.metric("Decision Tree accuracy", f"{tree_acc:.2%}")

    left, right = st.columns([1, 1.45], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### Class distribution")
            counts = df["class"].map({"e":"Edible", "p":"Poisonous"}).value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.1))
            ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90,
                   colors=["#4caa7a", "#f09a4a"], wedgeprops={"width":0.42, "edgecolor":"white"},
                   textprops={"fontsize":10})
            ax.set_title("Mushroom class labels", fontsize=12, color="#202943", pad=12)
            fig.patch.set_alpha(0)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    with right:
        with st.container(border=True):
            st.markdown("### Model accuracy comparison")
            chart_data = pd.DataFrame({"Model":["Bernoulli Naive Bayes", "Decision Tree"], "Accuracy":[nb_acc, tree_acc]})
            fig, ax = plt.subplots(figsize=(6.8, 3.1))
            bars = ax.bar(chart_data["Model"], chart_data["Accuracy"] * 100, color=["#5146c8", "#3984d6"], width=.55)
            ax.set_ylim(0, 105); ax.set_ylabel("Accuracy (%)"); ax.grid(axis="y", alpha=.22); ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", labelsize=9)
            for bar, value in zip(bars, chart_data["Accuracy"]):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.2, f"{value:.2%}", ha="center", fontsize=10, weight="bold")
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.info("The scores shown here are calculated from the same stratified 70/30 test split (random_state=42).")

elif page == "Predict mushroom":
    st.subheader("Predict mushroom class")
    st.write("Choose the observed characteristics. The model uses all 22 selected feature values to calculate class probabilities.")
    features = list(X.columns)
    # Commonly discussed attributes are placed first; remaining fields are available below.
    primary = ["odor", "gill-size", "cap-color", "habitat", "bruises", "stalk-shape"]
    remaining = [f for f in features if f not in primary]
    selections = {}
    with st.form("mushroom_features"):
        st.markdown("#### Main characteristics")
        cols = st.columns(3)
        for i, feature in enumerate(primary):
            values = sorted(X[feature].astype(str).unique().tolist())
            mapping = CATEGORY_NAMES.get(feature, {})
            options = {f"{mapping.get(v, v.title())} ({v})": v for v in values}
            with cols[i % 3]:
                chosen = st.selectbox(feature.replace("-", " ").title(), list(options.keys()), key=f"main_{feature}")
                selections[feature] = options[chosen]
        with st.expander("Other mushroom characteristics (16 attributes)"):
            more_cols = st.columns(3)
            for i, feature in enumerate(remaining):
                values = sorted(X[feature].astype(str).unique().tolist())
                mapping = CATEGORY_NAMES.get(feature, {})
                options = {f"{mapping.get(v, v.title())} ({v})": v for v in values}
                with more_cols[i % 3]:
                    chosen = st.selectbox(feature.replace("-", " ").title(), list(options.keys()), key=f"more_{feature}")
                    selections[feature] = options[chosen]
        submitted = st.form_submit_button("Analyse mushroom", use_container_width=True)

    if submitted:
        sample = pd.DataFrame([[selections[f] for f in features]], columns=features)
        sample_enc = encoder.transform(sample)
        probs = nb.predict_proba(sample_enc)[0]
        edible_prob = float(probs[list(nb.classes_).index("e")])
        poisonous_prob = float(probs[list(nb.classes_).index("p")])
        predicted = "Edible" if edible_prob >= poisonous_prob else "Poisonous"
        st.divider()
        st.markdown("### Prediction result")
        result_col, probability_col = st.columns([1, 1.4])
        with result_col:
            if predicted == "Poisonous":
                st.error(f"Predicted dataset class: {predicted}")
            else:
                st.success(f"Predicted dataset class: {predicted}")
        with probability_col:
            st.markdown(f"**Edible:** {edible_prob:.2%}")
            st.progress(edible_prob)
            st.markdown(f"**Poisonous:** {poisonous_prob:.2%}")
            st.progress(poisonous_prob)
        st.warning("Academic demonstration only. This model must never be used to decide whether a real mushroom is safe to eat.")

elif page == "Results & analysis":
    st.subheader("Model evaluation")
    st.caption("Evaluation on the held-out test set. Rows show actual classes; columns show predicted classes.")
    matrix = confusion_matrix(y_test, nb_pred, labels=["e", "p"])
    report = classification_report(y_test, nb_pred, labels=["e", "p"], target_names=["Edible", "Poisonous"], output_dict=True, zero_division=0)
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{nb_acc:.2%}")
    b.metric("Poisonous precision", f"{report['Poisonous']['precision']:.2%}")
    c.metric("Poisonous recall", f"{report['Poisonous']['recall']:.2%}")
    d.metric("Weighted F1-score", f"{report['weighted avg']['f1-score']:.2%}")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### Confusion matrix")
            st.dataframe(pd.DataFrame(matrix, index=["Actual edible", "Actual poisonous"], columns=["Predicted edible", "Predicted poisonous"]), use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("### Classification report")
            show = pd.DataFrame(report).T.loc[["Edible", "Poisonous", "accuracy", "macro avg", "weighted avg"]]
            st.dataframe(show.round(3), use_container_width=True)
    missed = int(((y_test == "p") & (nb_pred == "e")).sum())
    st.warning(f"In this test split, {missed} poisonous examples were classified as edible. This is an important limitation of the model.")

elif page == "Model comparison":
    st.subheader("Bernoulli Naive Bayes vs Decision Tree")
    results = []
    for name, pred in [("Bernoulli Naive Bayes", nb_pred), ("Decision Tree", tree_pred)]:
        rep = classification_report(y_test, pred, labels=["e", "p"], target_names=["Edible", "Poisonous"], output_dict=True, zero_division=0)
        results.append({"Model":name, "Accuracy":accuracy_score(y_test,pred), "Precision (poisonous)":rep["Poisonous"]["precision"], "Recall (poisonous)":rep["Poisonous"]["recall"], "F1 (poisonous)":rep["Poisonous"]["f1-score"]})
    result_df = pd.DataFrame(results).set_index("Model")
    st.dataframe(result_df.style.format("{:.2%}"), use_container_width=True)
    st.bar_chart(result_df[["Accuracy", "Precision (poisonous)", "Recall (poisonous)", "F1 (poisonous)"]])
    st.caption("Both models use the same train/test split and one-hot encoded input features. Results are specific to this split.")

else:
    st.subheader("Project information")
    with st.container(border=True):
        st.markdown("**Dataset:** UCI Mushroom dataset")
        st.markdown("**Records:** 8,124")
        st.markdown("**Input features:** 22 categorical attributes")
        st.markdown("**Target:** class (edible or poisonous)")
        st.markdown("**Main technique:** Bernoulli Naive Bayes")
        st.markdown("**Encoding:** One-Hot Encoding")
        st.markdown("**Smoothing:** Laplace smoothing, alpha = 1")
        st.markdown("**Baseline:** Decision Tree classifier")
        st.markdown("**Split:** 70/30, stratified, random_state = 42")
    st.markdown("**Unknown values:** `?` in stalk-root are retained as a separate category rather than being guessed or filled.")
    st.info("The model predicts labels from the UCI dataset. It is not a food-safety assessment and must not be used for real mushroom identification.")

st.divider()
st.caption("Bayesian Methods in Machine Learning · Group term project · UCI Mushroom dataset")
