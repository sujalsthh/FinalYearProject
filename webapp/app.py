"""
app.py - Bias-Reduced Resume Screening System (FYP web app)
Flask + SQLite + server-rendered Jinja (Tailwind CDN). Academic prototype.
"""
import os, sqlite3, datetime
from functools import wraps
from flask import (Flask, g, render_template, request, redirect, url_for,
                   session, flash, abort)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

import model_service as ms   # loads the model once at startup

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "app.db")
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED = {".pdf", ".docx"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "fyp-resume-screening-dev-key"
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024   # 8 MB upload cap

# --------------------------------------------------------------------------
# Database helpers
# --------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL,                -- 'candidate' | 'hr'
        company TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        hr_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        company TEXT NOT NULL,
        target_role TEXT NOT NULL,
        required_skills TEXT NOT NULL,     -- comma separated
        min_coverage REAL NOT NULL,
        min_confidence REAL NOT NULL,
        description TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (hr_id) REFERENCES users(id)
    );
    CREATE TABLE IF NOT EXISTS applications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id INTEGER NOT NULL,
        candidate_id INTEGER NOT NULL,
        cv_filename TEXT NOT NULL,
        status TEXT NOT NULL,              -- 'Eligible' | 'Rejected'
        reason TEXT,
        fit_score REAL,
        coverage REAL,
        role_confidence REAL,
        matched_skills TEXT,
        missing_skills TEXT,
        is_read INTEGER DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (job_id) REFERENCES jobs(id),
        FOREIGN KEY (candidate_id) REFERENCES users(id)
    );
    """)
    # --- lightweight migration: add HR-decision columns if missing ---
    cols = {r[1] for r in db.execute("PRAGMA table_info(applications)").fetchall()}
    if "hr_decision" not in cols:
        db.execute("ALTER TABLE applications ADD COLUMN hr_decision TEXT")   # NULL | 'Interview' | 'Not Selected'
    if "hr_message" not in cols:
        db.execute("ALTER TABLE applications ADD COLUMN hr_message TEXT")
    if "decided_at" not in cols:
        db.execute("ALTER TABLE applications ADD COLUMN decided_at TEXT")
    db.commit()
    db.close()

def seed_db():
    """Pre-load demo HR + candidate + a couple of job posts (idempotent)."""
    db = sqlite3.connect(DB_PATH); db.row_factory = sqlite3.Row
    if db.execute("SELECT COUNT(*) c FROM users").fetchone()["c"] == 0:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        db.execute("INSERT INTO users(username,password_hash,role,company,created_at) VALUES(?,?,?,?,?)",
                   ("techcorp_hr", generate_password_hash("demo123"), "hr", "TechCorp", now))
        db.execute("INSERT INTO users(username,password_hash,role,company,created_at) VALUES(?,?,?,?,?)",
                   ("candidate1", generate_password_hash("demo123"), "candidate", None, now))
        hr_id = db.execute("SELECT id FROM users WHERE username='techcorp_hr'").fetchone()["id"]
        db.execute("""INSERT INTO jobs(hr_id,title,company,target_role,required_skills,
                      min_coverage,min_confidence,description,created_at)
                      VALUES(?,?,?,?,?,?,?,?,?)""",
                   (hr_id, "Backend Java Developer", "TechCorp", "Java Developer",
                    "java,spring,hibernate,sql,rest apis,maven,junit", 0.5, 0.2,
                    "Build and maintain backend microservices.", now))
        db.execute("""INSERT INTO jobs(hr_id,title,company,target_role,required_skills,
                      min_coverage,min_confidence,description,created_at)
                      VALUES(?,?,?,?,?,?,?,?,?)""",
                   (hr_id, "Python Developer", "TechCorp", "Python Developer",
                    "python,django,flask,sql,rest apis,git,pytest", 0.5, 0.2,
                    "Develop data-driven Python services.", now))
        db.commit()
    db.close()

# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------
def current_user():
    uid = session.get("uid")
    if not uid:
        return None
    return get_db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()

@app.context_processor
def inject_user():
    return {"user": current_user()}

def login_required(role=None):
    def deco(f):
        @wraps(f)
        def wrapper(*a, **kw):
            u = current_user()
            if not u:
                return redirect(url_for("login"))
            if role and u["role"] != role:
                abort(403)
            return f(*a, **kw)
        return wrapper
    return deco

def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")

# --------------------------------------------------------------------------
# Auth routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    u = current_user()
    if not u:
        return redirect(url_for("login"))
    return redirect(url_for("hr_dashboard" if u["role"] == "hr" else "candidate_dashboard"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        role     = request.form["role"]
        company  = request.form.get("company", "").strip() or None
        if not username or not password or role not in ("candidate", "hr"):
            flash("Please fill all required fields.", "error")
        elif role == "hr" and not company:
            flash("Company name is required for hiring managers.", "error")
        else:
            db = get_db()
            try:
                db.execute("INSERT INTO users(username,password_hash,role,company,created_at) VALUES(?,?,?,?,?)",
                           (username, generate_password_hash(password), role, company, now_iso()))
                db.commit()
                flash("Account created - please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username already taken.", "error")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        u = get_db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if u and check_password_hash(u["password_hash"], password):
            session["uid"] = u["id"]
            return redirect(url_for("home"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# --------------------------------------------------------------------------
# Candidate routes
# --------------------------------------------------------------------------
@app.route("/candidate")
@login_required(role="candidate")
def candidate_dashboard():
    db = get_db(); uid = session["uid"]
    q = request.args.get("q", "").strip()
    if q:
        like = f"%{q.lower()}%"
        jobs = db.execute("""SELECT * FROM jobs WHERE lower(title) LIKE ? OR lower(company) LIKE ?
                             OR lower(required_skills) LIKE ? OR lower(target_role) LIKE ?
                             ORDER BY created_at DESC""", (like, like, like, like)).fetchall()
    else:
        jobs = db.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
    applied_job_ids = {r["job_id"] for r in
                       db.execute("SELECT job_id FROM applications WHERE candidate_id=?", (uid,)).fetchall()}
    notifications = db.execute("""SELECT a.*, j.title, j.company FROM applications a
                                  JOIN jobs j ON j.id=a.job_id
                                  WHERE a.candidate_id=? ORDER BY a.created_at DESC""", (uid,)).fetchall()
    companies_applied = db.execute("""SELECT COUNT(DISTINCT j.company) c FROM applications a
                                      JOIN jobs j ON j.id=a.job_id WHERE a.candidate_id=?""", (uid,)).fetchone()["c"]
    unread = sum(1 for n in notifications if n["is_read"] == 0)
    stats = {"applications": len(applied_job_ids), "companies": companies_applied, "unread": unread}
    return render_template("candidate_dashboard.html", jobs=jobs, notifications=notifications,
                           applied_job_ids=applied_job_ids, stats=stats, q=q)

@app.route("/apply/<int:job_id>", methods=["POST"])
@login_required(role="candidate")
def apply(job_id):
    db = get_db(); uid = session["uid"]
    job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not job:
        abort(404)
    file = request.files.get("cv")
    if not file or not file.filename:
        flash("Please choose a PDF or DOCX file.", "error")
        return redirect(url_for("candidate_dashboard"))
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED:
        flash("Only PDF or DOCX files are accepted.", "error")
        return redirect(url_for("candidate_dashboard"))
    fname = secure_filename(f"u{uid}_j{job_id}_{int(datetime.datetime.now().timestamp())}{ext}")
    fpath = os.path.join(UPLOAD_DIR, fname)
    file.save(fpath)

    # instant screening against this job's requirements
    job_dict = {"target_role": job["target_role"],
                "required_skills": [s.strip() for s in job["required_skills"].split(",")],
                "min_coverage": job["min_coverage"], "min_role_confidence": job["min_confidence"]}
    r = ms.screen_for_job(fpath, job_dict)

    db.execute("""INSERT INTO applications(job_id,candidate_id,cv_filename,status,reason,fit_score,
                  coverage,role_confidence,matched_skills,missing_skills,is_read,created_at)
                  VALUES(?,?,?,?,?,?,?,?,?,?,0,?)""",
               (job_id, uid, fname, r["status"], r["reason"], r["fit_score"], r["coverage"],
                r["role_confidence"], ",".join(r["matched_skills"]), ",".join(r["missing_skills"]), now_iso()))
    db.commit()
    flash(f"Application submitted - decision: {r['status']}. See your notifications.",
          "success" if r["status"] == "Eligible" else "info")
    return redirect(url_for("candidate_dashboard"))

@app.route("/notifications/read", methods=["POST"])
@login_required(role="candidate")
def mark_read():
    db = get_db()
    db.execute("UPDATE applications SET is_read=1 WHERE candidate_id=?", (session["uid"],))
    db.commit()
    return redirect(url_for("candidate_dashboard"))

@app.route("/application/<int:app_id>/withdraw", methods=["POST"])
@login_required(role="candidate")
def withdraw(app_id):
    db = get_db(); uid = session["uid"]
    row = db.execute("SELECT * FROM applications WHERE id=? AND candidate_id=?", (app_id, uid)).fetchone()
    if not row:
        abort(404)
    # remove the uploaded CV file too, then delete the application
    try:
        fp = os.path.join(UPLOAD_DIR, row["cv_filename"])
        if os.path.exists(fp):
            os.remove(fp)
    except OSError:
        pass
    db.execute("DELETE FROM applications WHERE id=?", (app_id,))
    db.commit()
    flash("Application withdrawn.", "info")
    return redirect(url_for("candidate_dashboard"))

# --------------------------------------------------------------------------
# HR routes
# --------------------------------------------------------------------------
@app.route("/hr")
@login_required(role="hr")
def hr_dashboard():
    db = get_db(); uid = session["uid"]
    jobs = db.execute("""SELECT j.*, (SELECT COUNT(*) FROM applications a WHERE a.job_id=j.id) AS applicants,
                         (SELECT COUNT(*) FROM applications a WHERE a.job_id=j.id AND a.status='Eligible') AS eligible
                         FROM jobs j WHERE j.hr_id=? ORDER BY j.created_at DESC""", (uid,)).fetchall()
    return render_template("hr_dashboard.html", jobs=jobs, roles=ms.CLASSES)

@app.route("/hr/post-job", methods=["POST"])
@login_required(role="hr")
def post_job():
    db = get_db(); u = current_user()
    title = request.form["title"].strip()
    target_role = request.form["target_role"]
    skills = request.form["required_skills"].strip()
    desc = request.form.get("description", "").strip()
    try:
        min_cov = max(0.0, min(1.0, float(request.form.get("min_coverage", 0.5))))
        min_conf = max(0.0, min(1.0, float(request.form.get("min_confidence", 0.2))))
    except ValueError:
        min_cov, min_conf = 0.5, 0.2
    if not title or not skills or target_role not in ms.CLASSES:
        flash("Please complete the job form correctly.", "error")
    else:
        db.execute("""INSERT INTO jobs(hr_id,title,company,target_role,required_skills,
                      min_coverage,min_confidence,description,created_at)
                      VALUES(?,?,?,?,?,?,?,?,?)""",
                   (u["id"], title, u["company"], target_role, skills, min_cov, min_conf, desc, now_iso()))
        db.commit()
        flash("Job posted.", "success")
    return redirect(url_for("hr_dashboard"))

@app.route("/hr/job/<int:job_id>/applicants")
@login_required(role="hr")
def job_applicants(job_id):
    db = get_db(); uid = session["uid"]
    job = db.execute("SELECT * FROM jobs WHERE id=? AND hr_id=?", (job_id, uid)).fetchone()
    if not job:
        abort(404)
    show = "all" if request.args.get("show") == "all" else "eligible"   # default: eligible only
    base = "SELECT * FROM applications WHERE job_id=?"
    order = " ORDER BY fit_score DESC, created_at ASC"
    if show == "eligible":
        apps = db.execute(base + " AND status='Eligible'" + order, (job_id,)).fetchall()
    else:
        apps = db.execute(base + order, (job_id,)).fetchall()
    n_total = db.execute("SELECT COUNT(*) c FROM applications WHERE job_id=?", (job_id,)).fetchone()["c"]
    n_elig  = db.execute("SELECT COUNT(*) c FROM applications WHERE job_id=? AND status='Eligible'",
                         (job_id,)).fetchone()["c"]
    return render_template("job_applicants.html", job=job, apps=apps,
                           show=show, n_total=n_total, n_elig=n_elig)

@app.route("/hr/application/<int:app_id>/cv")
@login_required(role="hr")
def view_cv(app_id):
    db = get_db(); uid = session["uid"]
    row = db.execute("""SELECT a.*, j.title, j.company, j.hr_id, j.target_role
                        FROM applications a JOIN jobs j ON j.id=a.job_id
                        WHERE a.id=?""", (app_id,)).fetchone()
    if not row or row["hr_id"] != uid:        # only the job owner may view
        abort(404)
    fpath = os.path.join(UPLOAD_DIR, row["cv_filename"])
    try:
        anon = ms.anonymize_resume(ms.extract_text(fpath))
    except Exception as e:
        anon = f"(Could not read CV file: {e})"
    return render_template("view_cv.html", app=row, anon=anon)

@app.route("/hr/application/<int:app_id>/decision", methods=["POST"])
@login_required(role="hr")
def hr_decision(app_id):
    db = get_db(); uid = session["uid"]
    row = db.execute("""SELECT a.id, j.hr_id, j.id AS job_id FROM applications a
                        JOIN jobs j ON j.id=a.job_id WHERE a.id=?""", (app_id,)).fetchone()
    if not row or row["hr_id"] != uid:        # only the job owner may decide
        abort(404)
    decision = request.form.get("decision")
    message  = request.form.get("message", "").strip()
    if decision not in ("Interview", "Not Selected"):
        flash("Invalid decision.", "error")
        return redirect(url_for("view_cv", app_id=app_id))
    # default message if HR left it blank
    if not message:
        message = ("You have been shortlisted for the next interview round."
                   if decision == "Interview" else
                   "Thank you for applying. You have not been selected for this role.")
    db.execute("""UPDATE applications SET hr_decision=?, hr_message=?, decided_at=?, is_read=0
                  WHERE id=?""", (decision, message, now_iso(), app_id))
    db.commit()
    flash(f"Decision sent to candidate: {decision}.", "success")
    return redirect(url_for("job_applicants", job_id=row["job_id"]))

# --------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    seed_db()
    app.run(debug=True, port=5000)
