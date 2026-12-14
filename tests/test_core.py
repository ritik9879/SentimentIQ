import joblib, pytest
from streamlit.testing.v1 import AppTest
from preprocessing import clean, word_counts, top_k

@pytest.mark.parametrize("raw,expected", [
    ("", ""), (None, ""), (42, ""), ("!!! 😀", ""), ("<br />Great", "great"),
    ("see http://x.com", "see"), ("not good", "not good"), ("never", "never"),
    ("isn't", "not"), ("running", "run"), ("the and is", "")])
def test_clean(raw, expected):
    assert clean(raw) == expected

def test_counts():
    assert word_counts(["a b a", "b a"]) == {"a": 3, "b": 2}

def test_top_k():
    assert top_k({"z": 1, "b": 2, "a": 2}, 2) == [("a", 2), ("b", 2)]

@pytest.mark.parametrize("model", ["Naive_Bayes", "Logistic_Regression"])
@pytest.mark.parametrize("text,label", [("A wonderful, excellent film. I loved it.", 1),
                                        ("Terrible, boring and awful. A waste.", 0)])
def test_predict(model, text, label):
    assert joblib.load(f"models/{model}.joblib").predict([clean(text)])[0] == label

def test_app_starts():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception

@pytest.mark.parametrize("page", ["Analyze a CSV", "Compare models", "History"])
def test_pages(page):
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
