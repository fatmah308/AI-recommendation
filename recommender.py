"""
DecodeLabs AI — Project 3
AI Recommendation Logic: Tech Stack Recommender
Author: [Your Name] | Batch 2026

Pipeline:
  INPUT  → User provides 3+ skills (onboarding survey bypasses cold start)
  PROCESS → TF-IDF vectorization + Cosine Similarity scoring (4-step ranking)
  OUTPUT → Top-3 job role recommendations with match scores
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ──────────────────────────────────────────────
# KNOWLEDGE BASE — Job Role Item Catalog
# Each role is an "item" in our content-based engine.
# Skills string = the item's feature vector (raw text).
# TF-IDF will weight specific terms higher than generic ones.
# ──────────────────────────────────────────────

JOB_ROLES = [
    {
        "title": "Data Scientist",
        "emoji": "📊",
        "skills": "python machine learning data analysis statistics numpy pandas scikit-learn tensorflow deep learning sql visualization jupyter",
        "description": "Build predictive models and extract insights from large datasets.",
    },
    {
        "title": "DevOps Engineer",
        "emoji": "⚙️",
        "skills": "aws docker kubernetes linux ci cd git jenkins ansible terraform cloud automation bash scripting",
        "description": "Bridge development and operations through automation and cloud infrastructure.",
    },
    {
        "title": "Backend Developer",
        "emoji": "🖥️",
        "skills": "python java nodejs sql rest api django flask databases postgresql mongodb microservices git",
        "description": "Design and maintain server-side logic, APIs, and databases.",
    },
    {
        "title": "Frontend Developer",
        "emoji": "🎨",
        "skills": "javascript react html css typescript nodejs redux ui ux figma responsive design web",
        "description": "Build interactive user interfaces and web experiences.",
    },
    {
        "title": "ML Engineer",
        "emoji": "🤖",
        "skills": "python tensorflow pytorch machine learning deep learning neural networks gpu cuda mlops model deployment docker",
        "description": "Deploy and scale machine learning models into production systems.",
    },
    {
        "title": "Cloud Architect",
        "emoji": "☁️",
        "skills": "aws azure google cloud kubernetes terraform docker networking security iam cost optimization devops",
        "description": "Design scalable cloud infrastructure and multi-cloud strategies.",
    },
    {
        "title": "Data Engineer",
        "emoji": "🔧",
        "skills": "python sql spark hadoop etl pipelines airflow kafka data warehousing bigquery snowflake dbt",
        "description": "Build and maintain data pipelines and warehousing systems.",
    },
    {
        "title": "Cybersecurity Analyst",
        "emoji": "🔒",
        "skills": "networking security linux firewalls penetration testing ethical hacking siem soc incident response python",
        "description": "Protect systems from threats through monitoring and ethical hacking.",
    },
    {
        "title": "Full Stack Developer",
        "emoji": "🌐",
        "skills": "javascript react nodejs python django sql html css rest api docker git databases",
        "description": "Build complete web applications from frontend to backend.",
    },
    {
        "title": "AI Research Engineer",
        "emoji": "🔬",
        "skills": "python pytorch tensorflow mathematics statistics research papers deep learning nlp computer vision transformers",
        "description": "Advance AI through research in deep learning and novel architectures.",
    },
    {
        "title": "Site Reliability Engineer",
        "emoji": "📡",
        "skills": "linux python kubernetes monitoring observability prometheus grafana ci cd automation cloud incident management",
        "description": "Ensure system reliability, uptime, and performance at scale.",
    },
    {
        "title": "Database Administrator",
        "emoji": "🗄️",
        "skills": "sql postgresql mysql oracle database design indexing performance tuning backup recovery replication",
        "description": "Design, optimize, and maintain enterprise database systems.",
    },
]

EXIT_COMMANDS = {"exit", "quit", "q", "bye"}


# ──────────────────────────────────────────────
# PHASE 1 — INPUT: Build TF-IDF Vector Space
# ──────────────────────────────────────────────

def build_engine():
    """
    Fit TF-IDF vectorizer on ALL job role skill strings.
    This creates the shared vocabulary space.
    User skills must map to this exact vocabulary — 
    discrepancies in naming (e.g. 'Web Design' vs 'Frontend')
    cause the similarity math to fail (as PDF warns).
    """
    skill_docs = [role["skills"] for role in JOB_ROLES]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None,       # keep all terms — 'python' is not a stop word here
        ngram_range=(1, 2),    # capture bigrams like 'machine learning', 'deep learning'
    )
    tfidf_matrix = vectorizer.fit_transform(skill_docs)
    return vectorizer, tfidf_matrix


# ──────────────────────────────────────────────
# PHASE 2 — PROCESS: 4-Step Ranking Pipeline
# ──────────────────────────────────────────────

def recommend(user_skills: list, vectorizer, tfidf_matrix, top_n: int = 3) -> list:
    """
    4-Step Ranking Pipeline (as per Project 3 spec):
    
    Step 1: INGESTION  — join user skills into a single query string
    Step 2: SCORING    — compute cosine similarity vs every job role
    Step 3: SORTING    — rank by score descending
    Step 4: FILTERING  — truncate to Top-N (prevents choice overload)
    
    Why cosine not euclidean?
    Cosine measures ANGLE (orientation of interests), not magnitude.
    A user with 3 skills vs 10 skills pointing in the same direction
    scores the same — only the direction matters.
    """
    # Step 1 — Ingestion
    user_query = " ".join(user_skills).lower()
    user_vec = vectorizer.transform([user_query])

    # Cold Start check — zero vector = no data density
    if user_vec.nnz == 0:
        print("\n⚠  Cold Start detected: none of your skills matched the vocabulary.")
        print("   Try skills from the suggestion list below.\n")
        return []

    # Step 2 — Scoring (cosine similarity: A·B / |A||B|)
    scores = cosine_similarity(user_vec, tfidf_matrix)[0]

    # Step 3 — Sorting (descending)
    ranked_indices = np.argsort(scores)[::-1]

    # Step 4 — Filtering (Top-N only)
    results = []
    for idx in ranked_indices[:top_n]:
        role = JOB_ROLES[idx]
        results.append({
            "rank":        len(results) + 1,
            "title":       role["title"],
            "emoji":       role["emoji"],
            "score":       round(float(scores[idx]), 4),
            "pct":         round(float(scores[idx]) * 100, 1),
            "description": role["description"],
        })

    return results


# ──────────────────────────────────────────────
# PHASE 3 — OUTPUT: Display Recommendations
# ──────────────────────────────────────────────

def display_results(results: list, user_skills: list):
    print("\n" + "═" * 55)
    print(f"  Top {len(results)} Recommendations for: {user_skills}")
    print("═" * 55)

    if not results:
        return

    for r in results:
        bar_filled = int(r["pct"] / 5)
        bar = "█" * bar_filled + "░" * (20 - bar_filled)
        print(f"\n  #{r['rank']}  {r['emoji']}  {r['title']}")
        print(f"       Match: [{bar}] {r['pct']}%")
        print(f"       {r['description']}")

    print()


def print_skill_hints():
    """Show all available skills from the vocabulary."""
    print("\n  Available skill keywords (pick 3+):")
    hints = [
        "python, javascript, java, sql, bash",
        "machine learning, deep learning, statistics",
        "docker, kubernetes, terraform, aws, azure",
        "react, html, css, typescript, nodejs",
        "git, ci cd, linux, networking, security",
        "pytorch, tensorflow, nlp, computer vision",
        "spark, kafka, etl, data warehousing, airflow",
    ]
    for h in hints:
        print(f"    · {h}")
    print()


# ──────────────────────────────────────────────
# INTERACTIVE SESSION LOOP
# ──────────────────────────────────────────────

def run_recommender(vectorizer, tfidf_matrix):
    print("\n" + "═" * 55)
    print("  DecodeLabs Project 3 — Tech Stack Recommender")
    print("  Content-Based Filtering · TF-IDF · Cosine Similarity")
    print("═" * 55)
    print_skill_hints()

    while True:
        print("Enter your skills (comma-separated, min 3):")
        raw = input("  Skills: ").strip()

        if raw.lower() in EXIT_COMMANDS:
            print("\n  Goodbye! Keep building. 🚀\n")
            break

        if not raw:
            continue

        # Parse and sanitize input
        user_skills = [s.strip() for s in raw.split(",") if s.strip()]

        if len(user_skills) < 3:
            print(f"\n  ⚠  Please enter at least 3 skills. You entered {len(user_skills)}.\n")
            continue

        # Run the 4-step pipeline
        results = recommend(user_skills, vectorizer, tfidf_matrix)
        display_results(results, user_skills)

        again = input("  Try another profile? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Goodbye! Keep building. 🚀\n")
            break
        print()


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n[INIT] Building TF-IDF vector space...")
    vectorizer, tfidf_matrix = build_engine()
    print(f"[INIT] Vocabulary: {len(vectorizer.vocabulary_)} unique terms")
    print(f"[INIT] Job roles indexed: {len(JOB_ROLES)}")

    run_recommender(vectorizer, tfidf_matrix)
