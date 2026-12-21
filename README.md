# 🍄 Mushroom Classification – Bayesian ML Project

Bernoulli Naive Bayes vs Decision Tree on the UCI Mushroom dataset, with a Streamlit interface.

## Structure
```
├── streamlit_app.py      # Streamlit web app (entry point)
├── requirements.txt      # dependencies
├── notebooks/            # Jupyter notebook with full project work
├── .streamlit/config.toml
└── README.md
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Public link (Streamlit Community Cloud)
1. Push this folder to a GitHub repo.
2. Go to share.streamlit.io → New app → pick repo, branch `main`, main file `streamlit_app.py`.
3. Deploy → you get `https://<name>.streamlit.app`.

> Academic demo only. Never use it to decide if a real mushroom is safe to eat.
