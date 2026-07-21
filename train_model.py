

import os, re, zipfile, string, nltk, joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model  import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus   import stopwords
from nltk.stem     import PorterStemmer

nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)
MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")
VECT_PATH  = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
DATA_PATH  = "sentiment140.csv"

os.makedirs(MODEL_DIR, exist_ok=True)

def download_dataset():
    os.system("kaggle datasets download -d kazanova/sentiment140 --unzip -p .")
    print("📥  Downloading Sentiment140 from Kaggle …")
    

    
    for f in os.listdir("."):
        if f.endswith(".csv") and "training" in f.lower():
            os.rename(f, DATA_PATH)
            break
    if not os.path.exists(DATA_PATH):
        # try any CSV if rename missed
        for f in os.listdir("."):
            if f.endswith(".csv"):
                os.rename(f, DATA_PATH)
                break
    print(f"✅  Dataset saved to {DATA_PATH}")

def load_data(sample_size=200_000):
    print(f"📊  Loading dataset (sample={sample_size:,}) …")
    cols = ["target", "id", "date", "flag", "user", "text"]
    df   = pd.read_csv(DATA_PATH, encoding="ISO-8859-1", header=None, names=cols)
    df   = df[["target", "text"]]
    df["label"] = df["target"].apply(lambda x: 1 if x == 4 else 0)  # 4=positive, 0=negative

    
    pos = df[df.label == 1].sample(sample_size // 2, random_state=42)
    neg = df[df.label == 0].sample(sample_size // 2, random_state=42)
    df  = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅  Loaded {len(df):,} rows  |  Positive: {df.label.sum():,}  Negative: {(df.label==0).sum():,}")
    return df

stemmer   = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+",    "", text)   # remove URLs
    text = re.sub(r"@\w+",              "", text)   # remove @mentions
    text = re.sub(r"#(\w+)",       r"\1", text)     # strip # but keep word
    text = re.sub(r"[^a-z\s]",         "", text)   # keep only letters
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

def preprocess_batch(texts):
    print("🔤  Preprocessing text …")
    processed = [preprocess(t) for t in texts]
    print("✅  Preprocessing complete.")
    return processed

def train(df):
    print("🧠  Vectorizing with TF-IDF …")
    X = preprocess_batch(df["text"].tolist())
    y = df["label"].values

    vectorizer = TfidfVectorizer(max_features=75_000, ngram_range=(1, 2), sublinear_tf=True)
    X_vec      = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🚀  Training Logistic Regression …")
    model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n📈  Test Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    
    joblib.dump(model,      MODEL_PATH)
    joblib.dump(vectorizer, VECT_PATH)
    print(f"💾  Model saved → {MODEL_PATH}")
    print(f"💾  Vectorizer saved → {VECT_PATH}")


if __name__ == "__main__":
    download_dataset()
    df = load_data(sample_size=200_000)
    train(df)
    print("\n✅  Training complete!  Run  python app.py  to start the web server.")
