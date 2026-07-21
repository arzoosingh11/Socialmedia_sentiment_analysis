# 🧠 SentimentIQ — Social Media Sentiment Analyzer
# Kaggle Sentiment140 + ML

A full-stack sentiment analysis web app. The ML model is trained on
**Kaggle's Sentiment140 dataset (1.6 million tweets)** using
**Logistic Regression + TF-IDF** and served via a **Flask** backend.

---

## 📁 Project Structure

```
sentiment_project/
├── app.py              ← Flask web server (backend)
├── train_model.py      ← ML training script (run once)
├── requirements.txt    ← Python dependencies
├── README.md
├── model/              ← Auto-created after training
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
└── templates/
    └── index.html      ← Frontend UI
```

---

```bash
pip install -r requirements.txt
```

---



**Mac / Linux:**
```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

Y
---

### Step 3 — Train the model (run once)

```bash
python train_model.py
```

This will:
- ✅ Download Sentiment140 from Kaggle (~80MB)
- ✅ Load and balance 200,000 tweets
- ✅ Preprocess text (remove URLs, mentions, stopwords, apply stemming)
- ✅ Vectorize using TF-IDF (75,000 features, unigrams + bigrams)
- ✅ Train Logistic Regression classifier
- ✅ Print accuracy (~78–80% on test set)
- ✅ Save model to `model/` folder

**Expected output:**
```
📥  Downloading Sentiment140 from Kaggle …
✅  Dataset saved to sentiment140.csv
📊  Loading dataset (sample=200,000) …
🔤  Preprocessing text …
🚀  Training Logistic Regression …

📈  Test Accuracy : 0.7923  (79.23%)
              precision  recall  f1-score
   Negative       0.79    0.80     0.79
   Positive       0.79    0.79     0.79

💾  Model saved → model/sentiment_model.pkl
✅  Training complete!
```

---

### Step 4 — Start the web server

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 🧪 How to Use

1. **Paste any social media text** or click a sample
2. Click **Analyze Sentiment**
3. View: sentiment label, score 0–100, bar breakdown, keyword signals, and insights

---

## 🔬 ML Pipeline

| Step | Detail |
|---|---|
| Dataset | Sentiment140 — 1.6M tweets (Kaggle: `kazanova/sentiment140`) |
| Labels | Binary: Positive (4→1) / Negative (0→0) |
| Preprocessing | Lowercase · remove URLs, @mentions, numbers · stopword removal · Porter stemming |
| Vectorization | TF-IDF with 75,000 features, ngram\_range=(1,2), sublinear\_tf=True |
| Model | Logistic Regression (max\_iter=1000, C=1.0, solver=lbfgs) |
| Train/Test split | 80% / 20% stratified |
| Accuracy | ~78–80% |

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Dataset | Kaggle Sentiment140 (1.6M tweets) |
| ML | scikit-learn — Logistic Regression + TF-IDF |
| Text Processing | NLTK (stopwords, Porter stemmer) |
| Backend | Python + Flask + Flask-CORS |
| Frontend | HTML + CSS + Vanilla JS |
| Model Storage | joblib (.pkl files) |


---

## 📊 Dataset Citation

> Go, A., Bhayani, R. and Huang, L., 2009.  
> *Twitter sentiment classification using distant supervision.*  
> CS224N Project Report, Stanford, 1(12), p.2009.  
> https://www.kaggle.com/datasets/kazanova/sentiment140
