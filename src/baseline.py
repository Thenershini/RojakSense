"""TF-IDF + Logistic Regression baseline, with the same settings as Part 1."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from cleaning import clean_for_tfidf, clean_text


class Baseline:
    def __init__(self, train):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
        features = self.vectorizer.fit_transform(train["text_tfidf"])
        self.model = LogisticRegression(class_weight="balanced", max_iter=2000)
        self.model.fit(features, train["label"])

    def predict(self, text):
        text = clean_for_tfidf(clean_text(text))
        return self.model.predict(self.vectorizer.transform([text]))[0]
