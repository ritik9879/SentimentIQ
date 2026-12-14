# SentimentIQ: Product Review Sentiment Analysis
Author: Ritik Raj

## Run (macOS, VS Code terminal, Python 3.12)
```bash
cd SentimentIQ
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_dataset.py
python train.py
python -m pytest tests -v
streamlit run app.py
```

## Dataset
IMDb 50K movie reviews ([Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)).
The script downloads a third-party GitHub copy (50,000 rows, 25,000 per class); it was not checksum-compared with Kaggle.
You can instead place the Kaggle CSV at `data/raw/IMDB Dataset.csv`.

## Results (9,915 held-out reviews, 49,573 after deduplication)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0.8776 | 0.8707 | 0.8879 | 0.8792 | 0.9473 |
| Logistic Regression | 0.8969 | 0.8895 | 0.9074 | 0.8983 | 0.9642 |

## Method and complexity
Clean, tokenize, stop-word removal (negations kept), Porter stemming, TF-IDF (fitted on training data only), 80:20 stratified split, seed 42.
Word counting uses a hash map: O(N) average time, O(V) space. Top-K sorts in O(V log V).

## Limitations
Trained on movie reviews, so product reviews need separate validation. No neutral class; sarcasm and mixed opinions are weak spots.
