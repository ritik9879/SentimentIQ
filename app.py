import json, sqlite3, time
from pathlib import Path
import joblib, pandas as pd, streamlit as st
from preprocessing import clean

ROOT = Path(__file__).parent
st.set_page_config(page_title="SentimentIQ", layout="wide")
if not (ROOT / "outputs/metrics.json").exists():
    st.error("No trained models found. Run `python train.py`, then reload."); st.stop()
info = json.loads((ROOT / "outputs/metrics.json").read_text())

@st.cache_resource
def load(name):
    return joblib.load(ROOT / f"models/{name.replace(' ', '_')}.joblib")

def db():
    c = sqlite3.connect(ROOT / "history.db")
    c.execute("CREATE TABLE IF NOT EXISTS history(ts TEXT DEFAULT CURRENT_TIMESTAMP, review TEXT, model TEXT, sentiment TEXT, probability REAL, ms REAL)")
    return c

page = st.sidebar.radio("SentimentIQ", ["Analyze a review", "Analyze a CSV", "Compare models", "History"])
name = st.sidebar.selectbox("Model", list(info["models"]), index=1)
st.sidebar.caption("Trained on movie reviews. Validate before using on product reviews.")
st.title(page)

if page == "Analyze a review":
    text = st.text_area("Review text")
    if st.button("Analyze review"):
        cleaned = clean(text)
        pipe = load(name); vec, model = pipe[0], pipe[-1]
        x = vec.transform([cleaned])
        if not x.nnz:
            st.warning("No known words found. Enter a longer English review."); st.stop()
        t = time.perf_counter(); p = float(pipe.predict_proba([cleaned])[0, 1]); ms = (time.perf_counter() - t) * 1000
        label = "positive" if p >= 0.5 else "negative"
        prob = max(p, 1 - p)
        (st.success if p >= 0.5 else st.error)(f"{label.title()}: model-estimated probability {prob:.1%} ({ms:.1f} ms)")
        st.write("Processed text:", cleaned)
        w = model.coef_[0] if hasattr(model, "coef_") else model.feature_log_prob_[1] - model.feature_log_prob_[0]
        s = pd.Series(x.data * w[x.indices], index=vec.get_feature_names_out()[x.indices]).sort_values()
        st.subheader("Terms that pushed the result")
        st.bar_chart(pd.concat([s.head(8), s.tail(8)]).groupby(level=0).first(), horizontal=True)
        st.caption("Above zero leans positive, below leans negative. These are model weights, not causes; class bias is not shown.")
        with db() as c:
            c.execute("INSERT INTO history(review,model,sentiment,probability,ms) VALUES(?,?,?,?,?)", (text, name, label, prob, ms))
elif page == "Analyze a CSV":
    f = st.file_uploader("CSV file", type="csv")
    if f:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            st.error(f"Could not read this CSV: {e}"); st.stop()
        col = st.selectbox("Review column", df.columns)
        cleaned = df[col].map(clean)
        ok = cleaned != ""
        if ok.any():
            p = load(name).predict_proba(cleaned[ok])[:, 1]
            df.loc[ok, "sentiment"] = ["positive" if v >= 0.5 else "negative" for v in p]
            df.loc[ok, "positive_probability"] = p
            st.bar_chart(df.sentiment.value_counts())
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False), "results.csv")
        st.info(f"{(~ok).sum()} empty or invalid rows were skipped.")
elif page == "Compare models":
    table = pd.DataFrame(info["models"]).T.drop(columns="confusion_matrix").astype(float)
    st.dataframe(table)
    st.success(f"Highest F1 on the test set: {table.f1.idxmax()}")
    for col, n in zip(st.columns(2), info["models"]):
        col.image(str(ROOT / f"outputs/cm_{n.replace(' ', '_')}.png"))
    for col, (s, words) in zip(st.columns(2), info["top_words"].items()):
        col.subheader(f"Frequent words in {s} reviews")
        col.bar_chart(pd.DataFrame(words, columns=["word", "count"]).set_index("word"), horizontal=True)
else:
    with db() as c:
        h = pd.read_sql("SELECT * FROM history ORDER BY ts DESC", c)
    q = st.text_input("Search reviews")
    h = h[h.review.str.contains(q, case=False, regex=False)] if q else h
    st.dataframe(h)
    st.download_button("Download history", h.to_csv(index=False), "history.csv")
    if st.checkbox("I want to delete all history") and st.button("Delete history"):
        with db() as c:
            c.execute("DELETE FROM history")
        st.rerun()
