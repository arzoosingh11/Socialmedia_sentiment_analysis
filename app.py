

import os, re, time, joblib, nltk, numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from nltk.corpus import stopwords
from nltk.stem   import PorterStemmer

nltk.download("stopwords", quiet=True)

app         = Flask(__name__)
CORS(app)

MODEL_PATH  = "model/sentiment_model.pkl"
VECT_PATH   = "model/tfidf_vectorizer.pkl"

model      = None
vectorizer = None

def load_model():
    global model, vectorizer
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECT_PATH):
        return False
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECT_PATH)
    print("✅  Model and vectorizer loaded.")
    return True

stemmer    = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+",    "", text)
    text = re.sub(r"@\w+",              "", text)
    text = re.sub(r"#(\w+)",       r"\1", text)
    text = re.sub(r"[^a-z\s]",         "", text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

POSITIVE_WORDS = {
    "love","great","amazing","awesome","excellent","good","happy","wonderful",
    "fantastic","best","perfect","beautiful","nice","enjoy","glad","thankful",
    "excited","brilliant","incredible","superb","delighted","pleased","helpful",
    "recommend","easy","fast","clean","friendly","reliable","impressive",
}
NEGATIVE_WORDS = {
    "hate","bad","terrible","awful","horrible","worst","poor","ugly","broken",
    "slow","disappoint","fail","useless","waste","problem","issue","error",
    "crash","annoying","frustrat","difficult","confus","disgust","regret",
    "avoid","scam","fake","disappoint","unreliable","overpriced",
}

def extract_keywords(text: str):
    words   = re.sub(r"[^a-zA-Z\s]", "", text.lower()).split()
    results = []
    seen    = set()
    for w in words:
        if len(w) < 4 or w in seen:
            continue
        seen.add(w)
        stem = stemmer.stem(w)
        if stem in [stemmer.stem(p) for p in POSITIVE_WORDS]:
            results.append({"word": w, "type": "positive"})
        elif stem in [stemmer.stem(n) for n in NEGATIVE_WORDS]:
            results.append({"word": w, "type": "negative"})
        elif w not in stop_words:
            results.append({"word": w, "type": "neutral"})
        if len(results) >= 10:
            break
    return results[:10]

def confidence_label(prob_pos: float) -> dict:
    
    score = int(prob_pos * 100)

    if prob_pos >= 0.75:
        label, emoji, sub = "Positive", "😊", "Strongly positive tone"
    elif prob_pos >= 0.55:
        label, emoji, sub = "Positive", "🙂", "Mildly positive tone"
    elif prob_pos <= 0.25:
        label, emoji, sub = "Negative", "😠", "Strongly negative tone"
    elif prob_pos <= 0.45:
        label, emoji, sub = "Negative", "😕", "Mildly negative tone"
    else:
        label, emoji, sub = "Neutral",  "😐", "Balanced or neutral tone"

    prob_neg = 1 - prob_pos

    
    uncertainty   = 1 - abs(prob_pos - 0.5) * 2   # 0 at extremes, 1 at 0.5
    neutral_share = int(uncertainty * 30)           # max 30% neutral
    pos_share     = int(prob_pos  * (100 - neutral_share))
    neg_share     = 100 - pos_share - neutral_share

    return {
        "sentiment":    label,
        "emoji":        emoji,
        "subtitle":     sub,
        "score":        score,
        "positive_pct": pos_share,
        "negative_pct": neg_share,
        "neutral_pct":  neutral_share,
    }

def build_insights(label: str, text: str, platform: str) -> list:
    word_count = len(text.split())
    has_emoji  = bool(re.search(r"[^\x00-\x7F]", text))
    has_url    = bool(re.search(r"http", text))
    exclaims   = text.count("!")

    insights = []

    if label == "Positive":
        insights.append({"icon": "💚", "text": f"The text carries an overall positive emotional tone — readers are likely to respond well to this content on {platform}."})
    elif label == "Negative":
        insights.append({"icon": "🔴", "text": f"The text expresses dissatisfaction or frustration — typical of complaint-style posts on {platform}."})
    else:
        insights.append({"icon": "⚖️", "text": f"The text is balanced with no strong positive or negative lean — common for informational posts on {platform}."})

    if exclaims >= 2:
        insights.append({"icon": "❗", "text": f"High exclamation usage ({exclaims}×) amplifies emotional intensity and engagement potential."})
    elif word_count < 15:
        insights.append({"icon": "📏", "text": "Short posts like this tend to have higher engagement rates on social media due to quick readability."})
    else:
        insights.append({"icon": "📝", "text": f"At {word_count} words, this post is detailed enough to convey nuance but may lose attention on fast-scroll platforms."})

    if has_emoji:
        insights.append({"icon": "😄", "text": "Emoji usage can reinforce or contradict the textual tone — always check alignment with the written message."})
    elif has_url:
        insights.append({"icon": "🔗", "text": "Posts with links often see lower organic reach on platforms like Instagram; consider removing or paraphrasing."})
    else:
        insights.append({"icon": "💡", "text": "Adding relevant emoji or a call-to-action can boost engagement for this type of content."})

    return insights[:3]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({"error": "Model not loaded. Run python train_model.py first."}), 503

    data     = request.get_json(silent=True) or {}
    text     = (data.get("text") or "").strip()
    platform = data.get("platform", "General")

    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text too long (max 2000 chars)."}), 400

    t0          = time.time()
    clean       = preprocess(text)
    vec         = vectorizer.transform([clean])
    prob_pos    = float(model.predict_proba(vec)[0][1])
    elapsed_ms  = int((time.time() - t0) * 1000)

    result      = confidence_label(prob_pos)
    result["keywords"] = extract_keywords(text)
    result["insights"] = build_insights(result["sentiment"], text, platform)
    result["model"]    = "Logistic Regression + TF-IDF (Sentiment140)"
    result["ms"]       = elapsed_ms

    return jsonify(result)

@app.route("/health")
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None,
        "dataset":      "Kaggle Sentiment140 (1.6M tweets)",
    })

if __name__ == "__main__":
    if not load_model():
        print("⚠️  No trained model found.")
        print("    Run:  python train_model.py  first.\n")
    else:
        print("🚀  Server ready at http://localhost:5000")
    app.run(debug=True, port=5000)
