# Intelligent Candidate Screening with Machine Learning



A machine learning and NLP project that screens and ranks candidate resumes against a job description using TF-IDF similarity, skill matching, and explainable scoring.



## Overview



This project was built to support faster and more consistent shortlisting decisions by comparing multiple resumes to a target job description.



The system processes resume files, extracts text, identifies relevant skills, computes similarity to the job description, and generates a ranked list of candidates with interpretable match scores.



## Features



- Upload and process multiple resumes in **PDF** or **TXT** format

- Paste a target **job description**

- Extract text from resumes automatically

- Clean and preprocess resume content

- Detect candidate skills from a predefined skills database

- Compute **TF-IDF + cosine similarity** between resumes and the job description

- Match **required** and **preferred** skills

- Generate a **final candidate match score**

- Assign recommendation labels such as:

   - **Strong Fit**
   - **Moderate Fit**
   - **Low Fit**

- Export ranked results as \*\*CSV\*\*



## Project Objectives



The main objective of this project is to build an interpretable candidate screening pipeline that can:


 - reduce manual resume review time
 - improve screening consistency
 - highlight matched and missing skills
 - support shortlist decision-making with explainable scoring


## Tech Stack
 - **Python**
 - **Streamlit**
 - **Pandas**
 - **NLTK**
 - **Scikit-learn**
 - **PyMuPDF**

## Machine Learning Approach



This project uses a lightweight and explainable machine learning workflow rather than heavy deep learning models.



## Core methods used

 - **TF-IDF Vectorization**  
Converts the job description and resumes into numerical text representations

 - **Cosine Similarity**  
Measures how closely each resume aligns with the job description

 - **Rule-based Skill Matching** 
Identifies which required and preferred skills are present in each candidate’s resume

 - **Weighted Scoring**  
Combines similarity and skill matching into a final score

### Scoring logic



The final match score is calculated using:

 - 55% job-description similarity
 - 30% required skills match
 - 15%preferred skills match



This keeps the system transparent and easy to explain.



## Repository Structure



```bash
├── app.py

├── Intelligent\_Candidate\_Screening\_with\_Machine\_Learning.ipynb

├── requirements.txt

├── README.md
```
## Installation

Clone the repository and install the required dependencies.



```bash
git clone <your-repo-url>

cd intelligent-candidate-screening

pip install -r requirements.txt

```



## Requirements

```text
streamlit
pymupdf
nltk
scikit-learn
pandas
```

## Running the Streamlit App



Start the app locally with:



```text
streamlit run app.py
```



\## Running the Notebook



Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab:

```bash
Intelligent_Candidate_Screening_with_Machine_Learning.ipynb
```



# How It Works

## Input

The user provides:

 - a job description
 - multiple resumes in PDF or TXT format
 - required and preferred skills


## Resume Processing

The system:
 - extracts text from each resume
 - cleans and normalizes the content
 - identifies skills and keywords


## Similarity Analysis

Each resume is compared against the job description using TF-IDF vectorization and cosine similarity.

## Skill Matching

The system checks whether each candidate matches:

 - required skills
 - preferred skills

## Candidate Ranking

A final weighted score is generated and candidates are ranked from best fit to lowest fit.

## Example Outputs



For each candidate, the system provides:
 - candidate name
 - file name
 - similarity score
 - matched required skills
 - missing required skills
 - matched preferred skills
 - final match score
 - recommendation label

## Use Cases



This project can be adapted for:
 - recruitment analytics
 - automated resume screening
 - shortlist support tools
 - HR decision-support systems
 - NLP-based candidate matching demos



## Example Project Statement



Developed a lightweight machine learning pipeline that analyzes resumes against a job description, ranks candidates by fit, and highlights matched and missing skills to support faster and more explainable shortlisting decisions.


## Why This Project Matters



Manual resume screening can be slow, subjective, and inconsistent. This project demonstrates how machine learning and NLP can be used to create a more structured and explainable screening workflow while remaining lightweight and practical.


## Author

Owen Nda Diche

