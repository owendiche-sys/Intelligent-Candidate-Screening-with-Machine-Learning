import re
from typing import Optional

import nltk
import pandas as pd
import pymupdf
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Intelligent Candidate Screening",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def setup_nltk():
    nltk.download("punkt")
    nltk.download("punkt_tab")
    nltk.download("stopwords")

    from nltk.corpus import stopwords
    return set(stopwords.words("english"))


STOP_WORDS = setup_nltk()

from nltk.tokenize import word_tokenize  # noqa: E402


SKILLS_DATABASE = [
    "python", "sql", "excel", "power bi", "tableau", "r", "machine learning",
    "deep learning", "data analysis", "data visualization", "statistics",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "nlp",
    "streamlit", "matplotlib", "seaborn", "spark", "hadoop", "aws", "azure",
    "google cloud", "git", "github", "docker", "linux", "java", "c++",
    "communication", "problem solving", "leadership", "project management",
    "etl", "data engineering", "forecasting", "regression", "classification",
    "time series", "dashboarding", "reporting"
]


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    text_chunks = []
    pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    page_count = len(pdf_doc)

    for page in pdf_doc:
        text_chunks.append(page.get_text())

    pdf_doc.close()
    return "\n".join(text_chunks), page_count


def extract_text_from_txt(file_bytes: bytes) -> tuple[str, None]:
    text = file_bytes.decode("utf-8", errors="ignore")
    return text, None


def clean_text(text: str) -> str:
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def extract_name_from_text(text: str, fallback_name: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return fallback_name

    first_line = lines[0]
    if 1 <= len(first_line.split()) <= 4 and len(first_line) < 50:
        return first_line.title()

    return fallback_name


def extract_skills(text: str, skills_db: list[str]) -> list[str]:
    found_skills = []
    for skill in skills_db:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text.lower()):
            found_skills.append(skill)
    return sorted(set(found_skills))


def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    tokens = word_tokenize(text.lower())
    clean_tokens = [
        token for token in tokens
        if token.isalpha() and token not in STOP_WORDS and len(token) > 2
    ]

    if not clean_tokens:
        return []

    freq = pd.Series(clean_tokens).value_counts()
    return freq.head(top_n).index.tolist()


def calculate_similarity(job_description: str, resume_texts: list[str]) -> list[float]:
    documents = [job_description] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(documents)

    job_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(resume_vectors, job_vector).flatten()
    return similarities.tolist()


def get_match_score(
    similarity_score: float,
    matched_required: int,
    total_required: int,
    matched_preferred: int,
    total_preferred: int,
) -> float:
    required_ratio = matched_required / total_required if total_required > 0 else 0
    preferred_ratio = matched_preferred / total_preferred if total_preferred > 0 else 0

    final_score = (
        0.55 * similarity_score +
        0.30 * required_ratio +
        0.15 * preferred_ratio
    ) * 100

    return round(final_score, 2)


def get_recommendation(score: float) -> str:
    if score >= 75:
        return "Strong Fit"
    if score >= 55:
        return "Moderate Fit"
    return "Low Fit"


def get_document_stats(text: str, page_count: Optional[int] = None) -> dict:
    words = [word for word in word_tokenize(text) if word.isalpha()]

    stats = {
        "Word Count": len(words),
        "Estimated Reading Time (mins)": round(len(words) / 200, 2),
    }

    if page_count is not None:
        stats["Page Count"] = page_count

    return stats


def build_export_csv(results_df: pd.DataFrame) -> bytes:
    return results_df.to_csv(index=False).encode("utf-8")


st.title("Intelligent Candidate Screening with Machine Learning")
st.caption(
    "Upload a job description and multiple resumes to rank candidates "
    "using TF-IDF similarity, skill matching, and explainable scoring."
)

with st.sidebar:
    st.header("Settings")

    keyword_count = st.slider(
        "Top keywords to show",
        min_value=5,
        max_value=20,
        value=10,
    )

    st.subheader("Skill Matching")
    required_skills_input = st.text_area(
        "Required skills, comma-separated",
        value="python, sql, pandas, scikit-learn",
        height=100,
    )

    preferred_skills_input = st.text_area(
        "Preferred skills, comma-separated",
        value="power bi, tableau, streamlit, machine learning",
        height=100,
    )


job_description = st.text_area(
    "Paste the job description",
    height=220,
    placeholder="Paste the job description here...",
)

uploaded_resumes = st.file_uploader(
    "Upload candidate resumes (PDF or TXT)",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

if not job_description.strip():
    st.info("Paste a job description to begin.")
    st.stop()

if not uploaded_resumes:
    st.info("Upload one or more resumes to screen candidates.")
    st.stop()

required_skills = [
    skill.strip().lower()
    for skill in required_skills_input.split(",")
    if skill.strip()
]

preferred_skills = [
    skill.strip().lower()
    for skill in preferred_skills_input.split(",")
    if skill.strip()
]

resume_records = []

for uploaded_file in uploaded_resumes:
    file_name = uploaded_file.name
    file_suffix = file_name.lower().split(".")[-1]
    file_bytes = uploaded_file.read()

    try:
        if file_suffix == "pdf":
            raw_text, page_count = extract_text_from_pdf(file_bytes)
            file_type = "PDF"
        elif file_suffix == "txt":
            raw_text, page_count = extract_text_from_txt(file_bytes)
            file_type = "TXT"
        else:
            continue
    except Exception as exc:
        st.warning(f"Could not read {file_name}: {exc}")
        continue

    cleaned_text = clean_text(raw_text)

    if not cleaned_text:
        st.warning(f"No readable text found in {file_name}.")
        continue

    candidate_name = extract_name_from_text(raw_text, fallback_name=file_name)
    found_skills = extract_skills(cleaned_text, SKILLS_DATABASE)
    top_keywords = extract_keywords(cleaned_text, top_n=keyword_count)
    stats = get_document_stats(cleaned_text, page_count=page_count)

    resume_records.append({
        "file_name": file_name,
        "candidate_name": candidate_name,
        "file_type": file_type,
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "skills": found_skills,
        "keywords": top_keywords,
        "stats": stats,
    })

if not resume_records:
    st.error("No valid resumes were processed.")
    st.stop()

similarity_scores = calculate_similarity(
    clean_text(job_description),
    [record["cleaned_text"] for record in resume_records]
)

results = []

for record, similarity_score in zip(resume_records, similarity_scores):
    candidate_skills = set(record["skills"])

    matched_required = sorted(
        [skill for skill in required_skills if skill in candidate_skills]
    )
    missing_required = sorted(
        [skill for skill in required_skills if skill not in candidate_skills]
    )
    matched_preferred = sorted(
        [skill for skill in preferred_skills if skill in candidate_skills]
    )
    missing_preferred = sorted(
        [skill for skill in preferred_skills if skill not in candidate_skills]
    )

    final_score = get_match_score(
        similarity_score=similarity_score,
        matched_required=len(matched_required),
        total_required=len(required_skills),
        matched_preferred=len(matched_preferred),
        total_preferred=len(preferred_skills),
    )

    results.append({
        "Candidate Name": record["candidate_name"],
        "File Name": record["file_name"],
        "File Type": record["file_type"],
        "Similarity Score": round(similarity_score * 100, 2),
        "Matched Required Skills": ", ".join(matched_required) if matched_required else "None",
        "Missing Required Skills": ", ".join(missing_required) if missing_required else "None",
        "Matched Preferred Skills": ", ".join(matched_preferred) if matched_preferred else "None",
        "Missing Preferred Skills": ", ".join(missing_preferred) if missing_preferred else "None",
        "Candidate Skills": ", ".join(record["skills"]) if record["skills"] else "None",
        "Top Keywords": ", ".join(record["keywords"]) if record["keywords"] else "None",
        "Final Match Score": final_score,
        "Recommendation": get_recommendation(final_score),
        "Word Count": record["stats"]["Word Count"],
        "Estimated Reading Time (mins)": record["stats"]["Estimated Reading Time (mins)"],
        "Page Count": record["stats"].get("Page Count", "N/A"),
        "cleaned_text": record["cleaned_text"],
        "raw_text": record["raw_text"],
    })

results_df = pd.DataFrame(results).sort_values(
    by="Final Match Score",
    ascending=False
).reset_index(drop=True)

st.subheader("Candidate Ranking")

overview_cols = st.columns(3)
overview_cols[0].metric("Candidates Processed", len(results_df))
overview_cols[1].metric("Top Score", f"{results_df['Final Match Score'].max():.2f}")
overview_cols[2].metric("Average Score", f"{results_df['Final Match Score'].mean():.2f}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Ranked Results", "Candidate Details", "Job Skills", "Download"]
)

with tab1:
    display_df = results_df.drop(columns=["cleaned_text", "raw_text"])
    st.dataframe(display_df, use_container_width=True, hide_index=True)

with tab2:
    selected_candidate = st.selectbox(
        "Select candidate",
        results_df["Candidate Name"].tolist(),
    )

    selected_row = results_df[results_df["Candidate Name"] == selected_candidate].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Final Match Score", selected_row["Final Match Score"])
    c2.metric("Similarity Score", selected_row["Similarity Score"])
    c3.metric("Recommendation", selected_row["Recommendation"])

    st.markdown("**Matched Required Skills**")
    st.write(selected_row["Matched Required Skills"])

    st.markdown("**Missing Required Skills**")
    st.write(selected_row["Missing Required Skills"])

    st.markdown("**Matched Preferred Skills**")
    st.write(selected_row["Matched Preferred Skills"])

    st.markdown("**Candidate Skills**")
    st.write(selected_row["Candidate Skills"])

    st.markdown("**Top Keywords**")
    st.write(selected_row["Top Keywords"])

    with st.expander("Show cleaned resume text"):
        st.text_area(
            "Cleaned Resume Text",
            value=selected_row["cleaned_text"][:5000],
            height=300,
        )

with tab3:
    st.markdown("**Required Skills**")
    st.write(", ".join(required_skills) if required_skills else "None")

    st.markdown("**Preferred Skills**")
    st.write(", ".join(preferred_skills) if preferred_skills else "None")

    st.markdown("**Job Description Preview**")
    st.text_area(
        "Job Description",
        value=job_description[:5000],
        height=320,
    )

with tab4:
    st.download_button(
        label="Download ranking as CSV",
        data=build_export_csv(results_df.drop(columns=["cleaned_text", "raw_text"])),
        file_name="candidate_screening_results.csv",
        mime="text/csv",
    )

st.success("Candidate screening completed successfully.")