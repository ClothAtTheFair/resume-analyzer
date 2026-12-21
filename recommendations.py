import re


def generate_recommendations(
    resume: str,
    analysis: dict
) -> list[str]:

    suggestions = []

    for skill in analysis["skill_analysis"]["missing"]:
        suggestions.append(
            f"The job description mentions '{skill}', "
            "but it was not detected in your resume. "
            "If you have relevant experience, explicitly "
            "describe it. Otherwise, treat it as a potential "
            "skills gap."
        )

    if analysis["semantic_score"] < 50:
        suggestions.append(
            "Your resume has relatively low contextual "
            "similarity to this job description. Consider "
            "emphasizing more relevant projects and experience."
        )

    weak_phrases = [
        "responsible for",
        "helped with",
        "worked on",
        "assisted with",
        "involved in"
    ]

    for phrase in weak_phrases:
        if phrase in resume.lower():
            suggestions.append(
                f"Replace vague wording such as '{phrase}' "
                "with a specific action and accomplishment "
                "where appropriate."
            )

    if not re.search(
        r"\b\d+(?:\.\d+)?\s*(?:%|million|billion|"
        r"users|seconds|hours|records|requests|ratings)",
        resume,
        flags=re.IGNORECASE
    ):
        suggestions.append(
            "Consider adding measurable accomplishments "
            "such as performance improvements, dataset sizes, "
            "user counts, or time savings where you have "
            "verified measurements."
        )

    return suggestions