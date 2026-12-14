import re
from functools import lru_cache
import nltk
from nltk.stem import PorterStemmer

try:
    from nltk.corpus import stopwords
    STOP = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP = set(stopwords.words("english"))
NEGATIONS = {"not", "no", "never", "nor"}
STOP -= NEGATIONS
stem = lru_cache(maxsize=None)(PorterStemmer().stem)

def clean(text):
    """Lowercase, strip HTML/URLs/punctuation, tokenize, drop stop words, stem."""
    if not isinstance(text, str):
        return ""
    t = text.lower().replace("’", "'")
    t = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"n't\b", " not", t)
    return " ".join(stem(w) for w in re.findall(r"[a-z]+", t)
                    if w not in STOP and len(w) > 1)

def word_counts(texts):
    """Hash map of token -> frequency. O(N) average time, O(V) space."""
    counts = {}
    for text in texts:
        for w in text.split():
            counts[w] = counts.get(w, 0) + 1
    return counts

def top_k(counts, k=20):
    """Sort by frequency, then word. O(V log V) time, O(V) space."""
    return sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:k]
