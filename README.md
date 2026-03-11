\# Intelligent Candidate Screening with Machine Learning



A machine learning and NLP project that screens and ranks candidate resumes against a job description using TF-IDF similarity, skill matching, and explainable scoring.



\## Overview



This project was built to support faster and more consistent shortlisting decisions by comparing multiple resumes to a target job description.



The system processes resume files, extracts text, identifies relevant skills, computes similarity to the job description, and generates a ranked list of candidates with interpretable match scores.



\## Features



\- Upload and process multiple resumes in \*\*PDF\*\* or \*\*TXT\*\* format

\- Paste a target \*\*job description\*\*

\- Extract text from resumes automatically

\- Clean and preprocess resume content

\- Detect candidate skills from a predefined skills database

\- Compute \*\*TF-IDF + cosine similarity\*\* between resumes and the job description

\- Match \*\*required\*\* and \*\*preferred\*\* skills

\- Generate a \*\*final candidate match score\*\*

\- Assign recommendation labels such as:

&nbsp; - \*\*Strong Fit\*\*

&nbsp; - \*\*Moderate Fit\*\*

&nbsp; - \*\*Low Fit\*\*

\- Export ranked results as \*\*CSV\*\*



\## Project Objectives



The main objective of this project is to build an interpretable candidate screening pipeline that can:



\- reduce manual resume review time

\- improve screening consistency

\- highlight matched and missing skills

\- support shortlist decision-making with explainable scoring



\## Tech Stack



\- \*\*Python\*\*

\- \*\*Streamlit\*\*

\- \*\*Pandas\*\*

\- \*\*NLTK\*\*

\- \*\*Scikit-learn\*\*

\- \*\*PyMuPDF\*\*



\## Machine Learning Approach



This project uses a lightweight and explainable machine learning workflow rather than heavy deep learning models.



\### Core methods used



\- \*\*TF-IDF Vectorization\*\*  

&nbsp; Converts the job description and resumes into numerical text representations



\- \*\*Cosine Similarity\*\*  

&nbsp; Measures how closely each resume aligns with the job description



\- \*\*Rule-based Skill Matching\*\*  

&nbsp; Identifies which required and preferred skills are present in each candidate’s resume



\- \*\*Weighted Scoring\*\*  

&nbsp; Combines similarity and skill matching into a final score



\### Scoring logic



The final match score is calculated using:



\- \*\*55%\*\* job-description similarity

\- \*\*30%\*\* required skills match

\- \*\*15%\*\* preferred skills match



This keeps the system transparent and easy to explain.



\## Repository Structure



```bash

.

├── app.py

├── Intelligent\_Candidate\_Screening\_with\_Machine\_Learning.ipynb

├── requirements.txt

├── README.md

```



\## Installation



Clone the repository and install the required dependencies.



```bash

git clone <your-repo-url>

cd intelligent-candidate-screening

pip install -r requirements.txt

```



\## Requirements

```text

streamlit

pymupdf

nltk

scikit-learn

pandas

```



\## Running the Streamlit App



Start the app locally with:



```text

streamlit run app.py

```



\## Running the Notebook



Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab:

```bash

Intelligent\_Candidate\_Screening\_with\_Machine\_Learning.ipynb

```



\#3 How It Works

1\. Input



The user provides:

&nbsp;- a job description

&nbsp;- multiple resumes in PDF or TXT format

&nbsp;- required and preferred skills



2\. Resume Processing



The system:

&nbsp;- extracts text from each resume

&nbsp;- cleans and normalizes the content

&nbsp;- identifies skills and keywords



3\. Similarity Analysis



Each resume is compared against the job description using TF-IDF vectorization and cosine similarity.



4\. Skill Matching



The system checks whether each candidate matches:

&nbsp;- required skills

&nbsp;- preferred skills



5\. Candidate Ranking



A final weighted score is generated and candidates are ranked from best fit to lowest fit.



\## Example Outputs



For each candidate, the system provides:

&nbsp;- candidate name

&nbsp;- file name

&nbsp;- similarity score

&nbsp;- matched required skills

&nbsp;- missing required skills

&nbsp;- matched preferred skills

&nbsp;- final match score

&nbsp;- recommendation label



\## Use Cases



This project can be adapted for:

&nbsp;- recruitment analytics

&nbsp;- automated resume screening

&nbsp;- shortlist support tools

&nbsp;- HR decision-support systems

&nbsp;- NLP-based candidate matching demos



\## Example Project Statement



Developed a lightweight machine learning pipeline that analyzes resumes against a job description, ranks candidates by fit, and highlights matched and missing skills to support faster and more explainable shortlisting decisions.



\## Future Improvements

Possible next steps include:

&nbsp;- extracting years of experience

&nbsp;- detecting education level and certifications

&nbsp;- adding section-aware resume parsing

&nbsp;- expanding the skills database by domain

&nbsp;- adding visual dashboards for recruiter insights

&nbsp;- supporting DOCX resumes

&nbsp;- integrating semantic embeddings for stronger matching

&nbsp;- building a recruiter feedback loop for supervised learning



\## Why This Project Matters



Manual resume screening can be slow, subjective, and inconsistent. This project demonstrates how machine learning and NLP can be used to create a more structured and explainable screening workflow while remaining lightweight and practical.



\## Author

Owen Nda Diche

