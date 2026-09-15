"""
model_service.py
----------------
Loads the trained MiniLM -> PCA(60) -> Linear SVM pipeline ONCE at import and
exposes screening helpers for the Flask app. Ported verbatim from
notebooks/04_inference_demo.ipynb so the web app behaves exactly like the demo.
"""
import os, re
import numpy as np
import pandas as pd
import pdfplumber, joblib
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer

# ---- paths (webapp/ lives inside FinalYearProject/) ----------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _p(*parts): return os.path.join(BASE, *parts)

# ---- spaCy NER (optional) ------------------------------------------------
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except Exception:
    HAS_SPACY = False

# ---- MiniLM encoder + trained artifacts ----------------------------------
print("[model_service] loading MiniLM encoder + SVM artifacts...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
svm    = joblib.load(_p("models", "minilm_svm.joblib"))
params = joblib.load(_p("models", "minilm_svm_params.joblib"))
CLASSES = params["classes"]

# calibrated copy for suitability % (LinearSVC has no predict_proba)
_Etr = np.load(_p("data", "processed", "_emb_train.npy"))
_ytr = pd.read_csv(_p("data", "processed", "y_train.csv")).squeeze()
_pipe = Pipeline([("pca", PCA(params["pca_components"], random_state=42)),
                  ("svm", LinearSVC(C=params["C"], class_weight="balanced",
                                    random_state=42, max_iter=5000))])
calibrated = CalibratedClassifierCV(_pipe, method="sigmoid", cv=5).fit(_Etr, _ytr)

# ---- relevance vocabulary (known IT skills) ------------------------------
SOFT = {"communication","teamwork","leadership","time management","data entry","customer service",
        "microsoft word","microsoft office","email","filing","punctuality","positive attitude",
        "problem solving","work ethic","photocopying","telephone handling","customer greeting",
        "good communication"}
_ps  = pd.read_csv(_p("data", "raw", "05_person_skills.csv")).dropna()
_top = _ps["skill"].astype(str).str.lower().str.strip().value_counts()
REL_SKILL_PHRASES = {s for s in _top.index[:500] if len(s) >= 3 and s not in SOFT}

# per-role characteristic skills (for skill-gap feedback)
_df  = pd.read_csv(_p("data", "processed", "resumes_final_preprocessed.csv"))
_tfv = TfidfVectorizer(max_features=4000, token_pattern=r"[a-z][a-z0-9+#.]{2,}")
_M   = _tfv.fit_transform(_df["final_text"])
_terms = np.array(_tfv.get_feature_names_out())
ROLE_TERMS = {}
for role in CLASSES:
    idx = (_df["label"] == role).values
    mean_w = np.asarray(_M[idx].mean(axis=0)).ravel()
    ROLE_TERMS[role] = [t for t in _terms[np.argsort(mean_w)[::-1][:25]] if t not in SOFT][:12]

# ---- text normalization (parity with NB02) -------------------------------
_contact = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
                      r"|(?:\+?\d[\d\s().-]{7,}\d)"
                      r"|(?:https?://)?(?:www\.)?\S*(?:linkedin|github)\S*", re.IGNORECASE)

def normalize_text(text):
    text = _contact.sub(" ", text)
    low = text.lower()
    if HAS_SPACY:
        return " ".join(t.lemma_ for t in nlp(low) if not t.is_space and not t.is_stop)
    return low

THRESHOLD      = 0.30
MIN_SKILL_HITS = 3

def count_skill_hits(text):
    t = text.lower()
    return sum(1 for p in REL_SKILL_PHRASES
               if re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", t))

# ---- file extraction -----------------------------------------------------
def extract_text(path):
    if str(path).lower().endswith(".docx"):
        from docx import Document
        d = Document(path); parts = [p.text for p in d.paragraphs]
        for tbl in d.tables:
            for row in tbl.rows:
                parts.append(" ".join(c.text for c in row.cells))
        return "\n".join(parts)
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)

# ---- anonymization (bias removal) ----------------------------------------
SKILL_GUARD = {"java","python","spring","boot","hibernate","docker","kubernetes","git","junit",
    "maven","aws","azure","gcp","react","angular","vue","node","django","flask","sql","mysql",
    "oracle","mongodb","redis","linux","jenkins","terraform","kafka","graphql","typescript",
    "javascript","html","css","tomcat","microservices","rest","apis","spark","tableau","selenium",
    "jira","scrum","agile","security","siem","splunk","wireshark","nessus","firewalls"}

def mask_header_name(text):
    lines = text.split("\n")
    for i, ln in enumerate(lines[:3]):
        s = ln.strip()
        if s and "@" not in s and not any(c.isdigit() for c in s) \
           and re.fullmatch(r"[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3}", s):
            lines[i] = "[NAME]"; break
    return "\n".join(lines)

_protect_pat = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
                          r"|(?:https?://)?(?:www\.)?\S*(?:linkedin|github)\S*"
                          r"|(?:\+?\d[\d\s().-]{7,}\d)", re.IGNORECASE)

def mask_ner_names(text):
    if not HAS_SPACY: return text
    ref = re.search(r"REFERENCES?", text, re.IGNORECASE)
    ref_start = ref.start() if ref else len(text)
    protected = [(m.start(), m.end()) for m in _protect_pat.finditer(text)]
    def in_protected(a, b):
        return any(a < pe and b > ps for ps, pe in protected)
    doc = nlp(text); spans = []
    for ent in doc.ents:
        if ent.label_ != "PERSON": continue
        if {w.lower() for w in re.findall(r"[A-Za-z]+", ent.text)} & SKILL_GUARD: continue
        if in_protected(ent.start_char, ent.end_char): continue
        if ent.start_char <= 200 or ent.start_char >= ref_start:
            spans.append(ent)
    for ent in sorted(spans, key=lambda e: -e.start_char):
        text = text[:ent.start_char] + "[NAME]" + text[ent.end_char:]
    return text

inst_pat = re.compile(
    r"\b(?:[A-Z][A-Za-z.&'-]+\s+){1,4}"
    r"(?:University|College|Institute|Polytechnic|Academy|Campus)\b"
    r"|\b(?:University|College|Institute)\s+of\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\b")
title_pat  = re.compile(r"\b(Mr|Mrs|Ms|Miss)\.?\s+", re.IGNORECASE)
gender_pat = re.compile(r"\b(he|she|him|her|his|hers|himself|herself)\b", re.IGNORECASE)

def anonymize_resume(text):
    text = mask_header_name(text)
    text = mask_ner_names(text)
    text = inst_pat.sub("[UNIVERSITY]", text)
    text = title_pat.sub("", text)
    text = gender_pat.sub("[GENDER]", text)
    return re.sub(r"[ \t]+", " ", text).strip()

# ---- the screening the app calls -----------------------------------------
def _present(skill, text):
    return re.search(r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])", text.lower()) is not None

def screen_for_job(path, job):
    """job = dict(target_role, required_skills[list], min_coverage, min_role_confidence)."""
    raw   = extract_text(path)
    clean = anonymize_resume(raw)
    canon = clean.lower()
    if count_skill_hits(canon) < MIN_SKILL_HITS:
        return {"status": "Rejected", "reason": "Insufficient relevant IT skills found in CV.",
                "coverage": 0.0, "matched_skills": [], "missing_skills": job["required_skills"],
                "role_confidence": 0.0, "fit_score": 0.0}
    req     = [s.strip().lower() for s in job["required_skills"] if s.strip()]
    matched = [s for s in req if _present(s, canon)]
    missing = [s for s in req if s not in matched]
    coverage = len(matched) / len(req) if req else 0.0
    probs = calibrated.predict_proba(embedder.encode([normalize_text(clean)], normalize_embeddings=True))[0]
    cls = list(calibrated.classes_)
    role_conf = float(probs[cls.index(job["target_role"])]) if job["target_role"] in cls else 0.0
    eligible = coverage >= job["min_coverage"] and role_conf >= job["min_role_confidence"]
    if eligible:
        reason = "Strong match - skills and role confidence meet the requirements."
    elif coverage < job["min_coverage"]:
        reason = "Skill coverage below the required level. Missing: " + (", ".join(missing) or "-")
    else:
        reason = f"Role confidence too low for {job['target_role']} (model is unsure this CV fits the role)."
    return {"status": "Eligible" if eligible else "Rejected", "reason": reason,
            "coverage": round(coverage, 3), "matched_skills": matched, "missing_skills": missing,
            "role_confidence": round(role_conf, 3),
            "fit_score": round(0.7 * coverage + 0.3 * role_conf, 4)}

print(f"[model_service] ready | roles={len(CLASSES)} | C={params['C']} | spaCy={HAS_SPACY}")
