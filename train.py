import json, time
import joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn import metrics as M
from preprocessing import clean, word_counts, top_k

def main():
    df = pd.read_csv("data/raw/IMDB Dataset.csv").dropna()
    raw = len(df)
    df["clean"] = df.review.map(clean)
    df = df[df.clean != ""].drop_duplicates("clean")
    y = (df.sentiment == "positive").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(df.clean, y, test_size=0.2, stratify=y, random_state=42)
    words = {s: top_k(word_counts(Xtr[ytr == v])) for s, v in [("positive", 1), ("negative", 0)]}
    out = {"raw_rows": raw, "rows_after_dedup": len(df), "train": len(Xtr), "test": len(Xte),
           "top_words": words, "models": {}}
    models = {"Naive Bayes": MultinomialNB(), "Logistic Regression": LogisticRegression(max_iter=1000)}
    for name, model in models.items():
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000), model)
        t = time.perf_counter(); pipe.fit(Xtr, ytr); fit = time.perf_counter() - t
        t = time.perf_counter(); p = pipe.predict_proba(Xte)[:, 1]; infer = time.perf_counter() - t
        pred = (p >= 0.5).astype(int)
        out["models"][name] = {
            "accuracy": M.accuracy_score(yte, pred), "precision": M.precision_score(yte, pred),
            "recall": M.recall_score(yte, pred), "f1": M.f1_score(yte, pred),
            "roc_auc": M.roc_auc_score(yte, p), "train_s": fit, "infer_s": infer,
            "confusion_matrix": M.confusion_matrix(yte, pred).tolist()}
        M.ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["negative", "positive"])
        plt.title(name); plt.tight_layout()
        plt.savefig(f"outputs/cm_{name.replace(' ', '_')}.png", dpi=150); plt.close()
        joblib.dump(pipe, f"models/{name.replace(' ', '_')}.joblib")
    json.dump(out, open("outputs/metrics.json", "w"), indent=2)
    pd.DataFrame(out["models"]).T.drop(columns="confusion_matrix").to_csv("outputs/model_comparison.csv")
    print(json.dumps(out))

if __name__ == "__main__":
    main()
