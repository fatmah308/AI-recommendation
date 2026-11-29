

## AI Recommendation Engine
`recommender.py` · `recommender_ui.html`

Content-based filtering · TF-IDF vectorization · Cosine Similarity · Top-3 ranking · Cold Start bypass

```bash
pip install scikit-learn numpy
python recommender.py
```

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


