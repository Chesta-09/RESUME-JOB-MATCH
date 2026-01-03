from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize(texts):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)
    return vectors
