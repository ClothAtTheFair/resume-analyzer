from functools import lru_cache
from transformers import pipeline

MODEL_ID = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"

LABELS = {
        "required": "a mandatory qualification for applicants",
        "preferred": "a desirable but optional qualification",
        "responsibility": "a responsibility or duty of the role",
        "other": "general information unrelated to applicant qualifications"
}

@lru_cache(maxsize=1)
def load_classifier():
    return pipeline(
        "zero-shot-classification",
        model=MODEL_ID,
        device=-1
    )

def classify_qualification( statement: str, section: str = "") -> dict:

    classifier = load_classifier()

    text = (
        f"Section: {section}\nStatement: {statement}"
        if section else statement
    )

    result = classifier(
        text,
        candidate_labels=list(LABELS.values()),
        hypothesis_template="This statement describes {}.",
        multi_label=False
    )

    reverse_labels = {
        value: key for key, value in LABELS.items()
    }

    predicted_label = reverse_labels[result["labels"][0]]
    score = float(result["scores"][0])

    return {
        "statement": statement,
        "section": section,
        "classification": (
            predicted_label if score >= 0.70 else "unknown"
        ),
        "score": score,
        "scores": {
            reverse_labels[label]: float(value)
            for label, value in zip(
                result["labels"],
                result["scores"]
            )
        }
    }
