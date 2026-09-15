# Bias-Reduced Resume Screening System

A full-stack web application that screens resumes for IT job roles while actively removing demographic bias, built as a Final Year Project.

Hiring teams often receive far more resumes than they can review manually, and that review process can carry unconscious bias based on a candidate's name, university, or gender. This system removes those personal details from every resume *before* it's scored, then matches the candidate to a suitable IT role and explains the result, giving hiring managers a ranked, anonymized shortlist and candidates transparent, instant feedback.

## Key Results

Evaluated on a held-out test set of 2,132 resumes, never seen during training or tuning:

| Metric | Training set | Test set |
|---|---|---|
| Accuracy | 94.80% | **93.76%** |
| Macro F1-score | 92.61% | **91.24%** |
| Weighted F1-score | 94.82% | 93.79% |
| Train-test gap | 1.04% | 1.04% |

The small train-test gap indicates the model generalizes well rather than memorizing the training data. Across 5-fold cross-validation, the model achieved a mean accuracy of 94.10% with a standard deviation of just 0.34%.

**Bias removal**: candidate name, university, and gender are stripped from the resume text via Named Entity Recognition and rule-based pattern matching *before* any scoring happens, so these attributes cannot influence the outcome at all, a stronger guarantee than relying on a model to simply "ignore" them.

## How It Works

1. **Anonymization** — spaCy NER plus regex rules replace candidate names, universities, and gendered pronouns with `[NAME]`, `[UNIVERSITY]`, and `[GENDER]` tags before any scoring occurs.
2. **Embedding** — the cleaned resume text is encoded into a 384-dimensional sentence embedding using `all-MiniLM-L6-v2`.
3. **Dimensionality reduction** — embeddings are reduced to 60 components via PCA.
4. **Classification** — a Linear SVM (regularization tuned via 5-fold cross-validation with a generalization-first selection rule) classifies the resume into one of eight IT role families.
5. **Calibration** — since Linear SVM doesn't natively output probabilities, a Platt-calibrated copy of the model produces a trustworthy suitability score.
6. **Two-stage gating** — a resume is first checked for general IT relevance, then scored against the specific requirements (skills, role confidence thresholds) of the job it's applied to.

## Tech Stack

- **Backend**: Flask, SQLite
- **ML/NLP**: `sentence-transformers` (MiniLM-L6-v2), scikit-learn (PCA, Linear SVM, `CalibratedClassifierCV`), spaCy (NER)
- **Frontend**: Server-rendered Jinja templates, Tailwind CSS
- **File handling**: `pdfplumber` (PDF extraction), `python-docx` (DOCX extraction)

## Dataset

Trained and evaluated on a public collection of real online resumes from Kaggle (~54,933 people across linked skills, education, and experience tables). Job titles were consolidated into 8 IT role families (Java Developer, Python Developer, Database Administrator, Network Administrator, Network Engineer, Security Analyst, Front End Developer, Project Manager), yielding 10,656 resumes split 80/20 into 8,524 training and 2,132 test records.

## Features

**For candidates:**
- Upload a resume (PDF/DOCX) and receive an instant eligibility decision with skill-gap feedback
- Browse and search open positions
- Track application status and withdraw applications

**For hiring managers:**
- Post jobs with required skills and confidence thresholds
- Review a ranked, anonymized shortlist, candidate identity is hidden from the reviewer
- Send interview/rejection decisions with custom messages

## Project Structure

```
├── webapp/
│   ├── app.py              # Flask routes, auth, database
│   ├── model_service.py    # MiniLM + PCA + SVM inference pipeline
│   └── templates/          # Jinja HTML templates
├── notebooks/               # Data cleaning, training, and evaluation notebooks
├── models/                  # Trained model artifacts
├── data/                    # Kaggle dataset and processed features
└── outputs/                 # Evaluation visualizations (confusion matrix, ROC curves, etc.)
```

## Running Locally

```bash
pip install -r requirements.txt
cd webapp
python app.py
```

The app seeds a demo HR account and candidate account on first run, and serves at `http://localhost:5000`.

---

*This project was developed as a Final Year Project (FYP-II). Full technical documentation, including literature review, system design diagrams, and complete evaluation results, is available on request.*
