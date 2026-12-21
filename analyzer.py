import re
import torch
import numpy as np

from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "all-MiniLM-L6-v2"
)

with open("skills.txt", "r", encoding="utf-8") as f:
    SKILLS = {line.strip() for line in f}

@lru_cache(maxsize=1)
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run download_model.py first.")

    return SentenceTransformer(str(MODEL_PATH), local_files_only=True, device=device)


def extract_skills(text: str) -> set[str]:
    text = text.lower()

    return {
        skill
        for skill in SKILLS
        if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text)}

def skill_analysis(resume: str, job: str) -> dict:
    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job)

    matched = resume_skills & job_skills
    missing = job_skills - resume_skills

    score = (len(matched) / len(job_skills) if job_skills else None)

    return {
        "score": score,
        "matched": sorted(matched),
        "missing": sorted(missing),
        "resume_skills": sorted(resume_skills),
        "jobs_skills": sorted(job_skills),
    }

def keyword_similarity(resume: str, job: str) -> float:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True)

    try:
        vectors = vectorizer.fit_transform([resume, job])
    except ValueError:
        return 0.0

    return float(
        cosine_similarity(vectors[0], vectors[1])[0][0]
    )


def split_text(text: str) -> list[str]:
    chunks = re.split(r"\n+|(?<=[.!?])\s+", text)

    return [
        chunk.strip()
        for chunk in chunks
        if len(chunk.split()) >= 4
    ]

def semantic_analysis(resume: str, job: str) -> dict:
    model = load_model()

    resume_chunks = split_text(resume) or [resume]
    job_chunks = split_text(job) or [job]

    resume_embeddings = model.encode(
        resume_chunks,
        normalize_embeddings=True
    )

    job_embeddings = model.encode(
        job_chunks,
        normalize_embeddings=True
    )

    similarity_matrix = (
        job_embeddings @ resume_embeddings.T
    )

    best_matches = np.argmax(
        similarity_matrix,
        axis=1
    )

    best_scores = np.max(
        similarity_matrix,
        axis=1
    )

    details = [
        {
            "requirement": requirement,
            "resume_evidence": resume_chunks[best_matches[i]],
            "similarity": float(best_scores[i])
        }
        for i, requirement in enumerate(job_chunks)
    ]

    return {
        "score": float(
            np.clip(best_scores, 0, 1).mean()
        ),
        "details": details
    }


def analyze_resume(resume: str, job: str) -> dict:
    skills = skill_analysis(resume, job)
    keywords = keyword_similarity(resume, job)
    semantic = semantic_analysis(resume, job)

    components = [
        (skills["score"], 0.45),
        (keywords, 0.15),
        (semantic["score"], 0.40)
    ]

    available = [
        (score, weight)
        for score, weight in components
        if score is not None
    ]

    total_score = sum(
        score * weight
        for score, weight in available
    ) / sum(
        weight for _, weight in available
    )

    return {
        "overall_score": round(total_score * 100, 2),
        "skill_analysis": skills,
        "keyword_score": round(keywords * 100, 2),
        "semantic_score": round(
            semantic["score"] * 100, 2
        ),
        "semantic_details": semantic["details"]
    }
