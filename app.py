import streamlit as st

from resume_parser import extract_text
from analyzer import analyze_resume
from recommendations import generate_recommendations


st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume Analyzer")
st.caption("Resume matching and ATS-style analysis")

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf", "docx", "txt"]
)

job_description = st.text_area(
    "Paste the job description",
    height=300
)

if st.button("Analyze Resume", type="primary"):

    if not uploaded_file or not job_description.strip():
        st.warning(
            "Please upload a resume and enter a job description."
        )
        st.stop()

    try:
        resume_text = extract_text(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        if not resume_text.strip():
            st.error(
                "No readable text was extracted. "
                "The resume may be a scanned document."
            )
            st.stop()

        with st.spinner("Analyzing resume..."):
            results = analyze_resume(
                resume_text,
                job_description
            )

            suggestions = generate_recommendations(
                resume_text,
                results
            )

    except Exception as error:
        st.error(f"Analysis failed: {error}")
        st.stop()

    st.header("Analysis Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Overall Match",
        f"{results['overall_score']:.1f}%"
    )

    skill_score = results["skill_analysis"]["score"]

    col2.metric(
        "Skills Match",
        f"{skill_score * 100:.1f}%"
        if skill_score is not None else "N/A"
    )

    col3.metric(
        "Semantic Match",
        f"{results['semantic_score']:.1f}%"
    )

    col4.metric(
        "Keyword Similarity",
        f"{results['keyword_score']:.1f}%"
    )

    st.progress(results["overall_score"] / 100)

    left, right = st.columns(2)

    with left:
        st.subheader("Matched Skills")

        for skill in results["skill_analysis"]["matched"]:
            st.success(skill)

    with right:
        st.subheader("Potential Skills Gaps")

        for skill in results["skill_analysis"]["missing"]:
            st.warning(skill)

    st.subheader("Recommended Improvements")

    for suggestion in suggestions:
        st.info(suggestion)

    if not suggestions:
        st.write("No issues detected by the current checks.")

    st.subheader("Requirement-Level Analysis")

    for match in results["semantic_details"]:

        with st.expander(match["requirement"]):

            st.write(
                "Closest resume evidence:",
                match["resume_evidence"]
            )

            st.metric(
                "Semantic Similarity",
                f"{match['similarity']:.2f}"
            )

    with st.expander("View Extracted Resume"):
        st.text(resume_text)

    st.caption(
        "Scores are estimates from this application's "
        "matching algorithm, not official employer ATS scores."
    )