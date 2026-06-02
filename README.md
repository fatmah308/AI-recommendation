# DecodeLabs AI Projects — Batch 2026

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?style=flat-square)
![Status](https://img.shields.io/badge/Projects-3%2F3_Complete-00c47a?style=flat-square)

---

## Project 1 — Rule-Based AI Chatbot
`chatbot.py` · `index.html`

Dictionary-based chatbot · O(1) lookup · IPO model · zero hallucination

## Project 2 — KNN Iris Classifier
`classifier.py` · `classifier_ui.html`

KNN · StandardScaler · 80/20 split · Confusion Matrix · F1 Score · 100% accuracy

```bash
pip install scikit-learn numpy
python classifier.py
```

## Project 3 — AI Recommendation Engine
`recommender.py` · `recommender_ui.html`

Content-based filtering · TF-IDF vectorization · Cosine Similarity · Top-3 ranking · Cold Start bypass

```bash
pip install scikit-learn numpy
python recommender.py
```

### How Project 3 works

**Why TF-IDF over binary vectors?**
Binary vectors treat "Python" and "software" as equally important. TF-IDF penalizes generic high-frequency terms and rewards specific rare ones — "Kubernetes" gets a higher weight than "code".

**Why Cosine Similarity over Euclidean?**
Euclidean is sensitive to vector magnitude. A long job description and a short one with identical skills look far apart. Cosine measures only the *angle* — the orientation of interests, not their size. `cos(θ) = A·B / ‖A‖‖B‖`

**The 4-step ranking pipeline:**
1. Ingestion — capture user skills (min 3 for data density)
2. Scoring — cosine similarity vs every job role
3. Sorting — descending by score
4. Filtering — Top-3 truncation (prevents choice overload)

**Cold Start bypass:** min-3 skills requirement is the onboarding survey — it bootstraps the vector and prevents a zero-vector profile.

---

Fatima Aleem · DecodeLabs Batch 2026
