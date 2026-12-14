from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

URL = "https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv"
path = Path(__file__).parents[1] / "data/raw/IMDB Dataset.csv"
path.parent.mkdir(parents=True, exist_ok=True)
if not path.exists():
    urlretrieve(URL, path)
df = pd.read_csv(path)
assert {"review", "sentiment"} <= set(df.columns), "Unexpected columns"
print(df.shape, df.sentiment.value_counts().to_dict())
