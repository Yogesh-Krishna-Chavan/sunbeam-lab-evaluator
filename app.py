"""
Sunbeam Lab Evaluator — Submit & Check Result (with persistence)

Two tabs:
  1. Submit Assignment : student enters Roll No + Email, uploads a .zip.
     The submission is STORED in a local SQLite database.
  2. Check Result      : enter a Roll No. If not graded yet, the stored
     submission is evaluated by the LLM, the result is saved, and shown.
     If already graded, the saved result is shown instantly.

The exam question and marking scheme are NOT entered through the UI. They live
in `marking_scheme.json` next to this file, and every submission is graded
against that file. To change the exam, edit that JSON file.

Run:
    streamlit run app.py

Setup:
    pip install streamlit ollama pydantic pandas python-dotenv
    ollama pull qwen2.5:7b
"""

import os
import io
import json
import sqlite3
import zipfile
import tempfile
from datetime import datetime
from typing import List, Optional

import streamlit as st
import pandas as pd
import ollama
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load variables from a .env file (e.g. MARKING_SCHEME) into os.environ.
load_dotenv()


# ------------------------------------------------------------------ config
MODEL = "qwen2.5-coder:latest"
DB_PATH = "submissions.db"

# The exam question + marking scheme are loaded from a JSON file (not the UI).
# Point MARKING_SCHEME env var at a different file to grade a different paper:
#     MARKING_SCHEME=schemes/dbms_paper.json streamlit run app.py
# A relative path is resolved against this script's directory. Defaults to
# marking_scheme.json.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_scheme_env = os.environ.get("MARKING_SCHEME", "marking_scheme.json")
SCHEME_PATH = (_scheme_env if os.path.isabs(_scheme_env)
               else os.path.join(_BASE_DIR, _scheme_env))

# Only actual source-code files are sent to the LLM. Docs/config/data files
# (.txt, .json, .yml, .html, .css, ...) are skipped to minimize tokens.
# EXCEPTION: README files are always included (many schemes grade the README),
# regardless of their extension — see read_zip_bytes.
CODE_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cs", ".go",
            ".cpp", ".cc", ".c", ".h", ".hpp", ".rb", ".php", ".sql", ".sh"}
MAX_FILE_CHARS = 8000
MAX_BUNDLE_CHARS = 15000


# ------------------------------------------------------------------ schema
class EvidenceItem(BaseModel):
    """One concrete piece of proof pulled from the student's code.

    Splitting evidence into required sub-fields forces the model to be
    specific — it cannot get away with a vague sentence, because each part
    (which file, which lines, the exact code) must be filled separately.
    """
    file: str = Field(
        description="Exact file name the proof comes from, e.g. cli.py. "
                    "If the feature is absent, name the file you searched.")
    lines: str = Field(
        description="Line number or range from the 'NN |' prefixes, e.g. "
                    "'12' or '5-8'. Use 'none' only if the feature is absent.")
    code_quote: str = Field(
        description="The exact line(s) of code copied verbatim from those "
                    "lines. If the feature is absent, write "
                    "'<feature not found>'.")
    explanation: str = Field(
        description="One sentence: how this code supports (or fails) the "
                    "criterion.")


class SectionScore(BaseModel):
    criterion: str = Field(description="Exact criterion name from the scheme.")
    max_marks: float = Field(description="Max marks for this criterion.")
    awarded_marks: float = Field(
        description="Marks awarded (partial allowed, never above max_marks).")
    comment: str = Field(
        description="One or two sentences justifying the awarded marks.")
    evidence: List[EvidenceItem] = Field(
        description="1-3 concrete evidence items proving the score. Never "
                    "empty — if the feature is missing, provide one item "
                    "naming the file searched and code_quote "
                    "'<feature not found>'.")


class Evaluation(BaseModel):
    addresses_question: bool = Field(
        default=True,
        description="True only if the submission is a genuine attempt at the "
                    "application described in the EXAM QUESTION. Set to FALSE "
                    "if the code implements a completely different application "
                    "(different domain/purpose) — e.g. an employee-management "
                    "system submitted for a to-do app. A wrong application "
                    "scores ZERO regardless of its internal quality.")
    relevance_reason: str = Field(
        default="",
        description="One sentence: what application the code actually "
                    "implements, and why it does or does not match the exam "
                    "question.")
    student_id: str
    sections: List[SectionScore]
    total_marks: float
    max_total: float
    overall_comments: str


def evidence_to_text(items) -> str:
    """Render a list of EvidenceItem into readable lines for reports/tables."""
    out = []
    for e in items:
        loc = f"{e.file}:{e.lines}" if e.lines and e.lines.lower() != "none" \
            else e.file
        quote = e.code_quote.strip()
        if quote and quote != "<feature not found>":
            out.append(f"{loc}  `{quote}`  — {e.explanation}")
        else:
            out.append(f"{loc}  (not found) — {e.explanation}")
    return "\n".join(out) if out else "(no evidence provided)"




# ------------------------------------------------------------------ exam config
def validate_scheme(obj):
    """Validate an instructor-supplied scheme dict.

    Returns (normalised_scheme, error_message). On success error_message is "".
    """
    if not isinstance(obj, dict):
        return None, "Scheme must be a JSON object."
    title = obj.get("exam_title")
    if not isinstance(title, str) or not title.strip():
        return None, "Scheme needs a non-empty 'exam_title'."
    criteria = obj.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        return None, "Scheme needs a non-empty 'criteria' list."
    clean = []
    for i, c in enumerate(criteria, 1):
        if not isinstance(c, dict):
            return None, f"Criterion #{i} must be an object."
        crit = c.get("criterion")
        desc = c.get("description", "")
        if not isinstance(crit, str) or not crit.strip():
            return None, f"Criterion #{i} needs a 'criterion' name."
        try:
            marks = float(c.get("max_marks"))
        except (TypeError, ValueError):
            return None, f"Criterion #{i} ('{crit}') needs numeric 'max_marks'."
        if marks <= 0:
            return None, f"Criterion #{i} ('{crit}') 'max_marks' must be > 0."
        clean.append({"criterion": crit.strip(), "max_marks": marks,
                      "description": str(desc).strip()})
    return {"exam_title": title.strip(), "criteria": clean}, ""


def load_exam():
    """Load the exam question + marking scheme from marking_scheme.json.

    Returns {"question": str, "scheme": {"exam_title", "criteria": [...]}}.
    Raises with a clear message if the file is missing or invalid so the app
    fails loudly instead of grading against nothing.
    """
    with open(SCHEME_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    question = raw.get("question", "")
    scheme, err = validate_scheme(raw)
    if err:
        raise ValueError(f"{SCHEME_PATH}: {err}")
    return {"question": question, "scheme": scheme}


# ------------------------------------------------------------------ database
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS submissions (
            roll_no    TEXT PRIMARY KEY,
            email      TEXT,
            zip_blob   BLOB,
            filename   TEXT,
            submitted_at TEXT,
            status     TEXT,          -- SUBMITTED | COMPLETED
            result_json TEXT          -- stored Evaluation as JSON (nullable)
        )
    """)
    conn.commit()
    return conn


def save_submission(roll_no, email, zip_bytes, filename):
    conn = db()
    conn.execute(
        "REPLACE INTO submissions "
        "(roll_no, email, zip_blob, filename, submitted_at, status, result_json) "
        "VALUES (?,?,?,?,?,?,?)",
        (roll_no, email, zip_bytes, filename,
         datetime.now().isoformat(timespec="seconds"), "SUBMITTED", None),
    )
    conn.commit()
    conn.close()


def get_submission(roll_no):
    conn = db()
    row = conn.execute(
        "SELECT roll_no, email, zip_blob, filename, submitted_at, status, "
        "result_json FROM submissions WHERE roll_no=?", (roll_no,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    keys = ["roll_no", "email", "zip_blob", "filename", "submitted_at",
            "status", "result_json"]
    return dict(zip(keys, row))


def save_result(roll_no, evaluation: Evaluation):
    conn = db()
    conn.execute(
        "UPDATE submissions SET status=?, result_json=? WHERE roll_no=?",
        ("COMPLETED", evaluation.model_dump_json(), roll_no),
    )
    conn.commit()
    conn.close()


# ------------------------------------------------------------------ grading
def read_zip_bytes(zip_bytes: bytes):
    """Unzip the submission and bundle source-code files (+ any README).

    Returns (bundle_text, included_filenames). If the bytes are not a valid
    zip archive, returns ("", []) so the caller can report the error. Only
    files whose extension is in CODE_EXT are read — EXCEPT README files, which
    are always included because schemes commonly grade documentation. Docs,
    config, data and build artefacts are otherwise skipped to save tokens.
    """
    # 1) Verify the upload is actually a valid zip before doing anything else.
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        if zf.testzip() is not None:      # first corrupt member, if any
            return "", []
    except zipfile.BadZipFile:
        return "", []

    tmp = tempfile.mkdtemp()
    zf.extractall(tmp)

    # 2) Collect code files, plus README files regardless of extension.
    code_files, readme_files = [], []
    for root, dirs, files in os.walk(tmp):
        dirs[:] = [d for d in dirs if d not in
                   {"node_modules", ".git", "__pycache__", "venv", ".venv"}]
        for name in files:
            is_readme = name.lower().startswith("readme")
            # README always kept; other files must be recognised source code.
            if not is_readme and \
                    os.path.splitext(name)[1].lower() not in CODE_EXT:
                continue                  # skip non-code files → fewer tokens
            fp = os.path.join(root, name)
            (readme_files if is_readme else code_files).append(fp)

    # 3) Bundle within the char budget (README first for grading context).
    bundle, included, budget = "", [], MAX_BUNDLE_CHARS
    for fp in readme_files + sorted(code_files):
        if budget <= 0:
            break
        try:
            text = open(fp, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        if len(text) > MAX_FILE_CHARS:
            text = text[:MAX_FILE_CHARS] + "\n... [truncated] ..."
        rel = os.path.basename(fp)
        # Prefix line numbers so the model can cite exact lines in evidence.
        numbered = "\n".join(f"{i:>4} | {ln}"
                             for i, ln in enumerate(text.splitlines(), 1))
        block = f"\n===== FILE: {rel} =====\n{numbered}\n"
        bundle += block[:budget]
        included.append(rel)
        budget -= len(block)
    return bundle, included


def scheme_max_total(scheme):
    return sum(float(c["max_marks"]) for c in scheme["criteria"])


def scheme_as_text(scheme):
    lines = [f"- {c['criterion']} (max {c['max_marks']}): {c['description']}"
             for c in scheme["criteria"]]
    return (f"Exam: {scheme['exam_title']}\nTotal: {scheme_max_total(scheme):g}\n"
            "Criteria:\n" + "\n".join(lines))


SYSTEM_PROMPT = """You are a strict but fair programming exam evaluator.
Grade the student's code against the marking scheme. Rules:
0. RELEVANCE FIRST. Before scoring, decide whether the submission is a genuine
   attempt at the application described in the EXAM QUESTION. Judge by what the
   application actually DOES (its domain and purpose), not by surface features
   like "has a class", "uses a list", or "writes JSON" — an unrelated program
   can share those. If the code implements a completely different application
   (e.g. an employee-management system for a to-do app assignment), set
   addresses_question=false, explain in relevance_reason, and award 0 to EVERY
   criterion. A correct implementation of the WRONG application scores ZERO.
   Only when addresses_question=true do the marking-scheme rules below apply.
1. Score EVERY criterion, no more, no fewer.
2. Award PARTIAL marks for partially correct work.
3. EVIDENCE is mandatory. For each criterion give 1-3 evidence items. Each
   evidence item has four fields you MUST fill from the ACTUAL code:
     - file:        the exact file name (e.g. cli.py)
     - lines:       the line number/range from the "NN |" prefixes (e.g. 5-8)
     - code_quote:  the exact line(s) copied VERBATIM from the code
     - explanation: one sentence linking that code to the criterion
   Do NOT paraphrase code in code_quote — copy it character-for-character.
   If a required feature is ABSENT, still give one item: name the file you
   searched, lines='none', code_quote='<feature not found>', and explain.
4. The comment explains the score; the evidence PROVES it with real code.
5. Accept any valid approach; don't penalise correct-but-different solutions.
6. awarded_marks never exceeds max_marks.
7. Respond ONLY with JSON matching the schema."""


def evaluate(student_id, bundle, files, question, scheme) -> Evaluation:
    prompt = f"""EXAM QUESTION:
{question}

MARKING SCHEME:
{scheme_as_text(scheme)}

STUDENT SUBMISSION (id: {student_id}):
Files: {', '.join(files) or '(none)'}

The code below is shown with "NN |" line-number prefixes. Use those numbers
for the 'lines' field of each evidence item (the prefixes are NOT part of the
student's code — do not include them in code_quote).

--- CODE ---
{bundle}
--- END CODE ---

Return EXACTLY {len(scheme['criteria'])} sections — one per criterion, in the
SAME ORDER as the marking scheme above, using the criterion names verbatim.
For each section set awarded_marks (0..max, partial allowed), a comment, and
an 'evidence' list of 1-3 items. Every evidence item must have file, lines,
code_quote (verbatim), and explanation. Set max_total to
{scheme_max_total(scheme):g}. Return JSON only."""

    schema = Evaluation.model_json_schema()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]

    # Small local models occasionally emit malformed JSON. Retry a few times,
    # feeding the error back so the model can correct itself.
    ev, last_err = None, ""
    for attempt in range(3):
        try:
            resp = ollama.chat(
                model=MODEL,
                messages=messages,
                format=schema,
                options={"temperature": 0, "num_ctx": 8192},
            )
            ev = Evaluation.model_validate_json(resp["message"]["content"])
            break
        except Exception as e:
            last_err = str(e)[:200]
            ev = None
            messages.append({
                "role": "user",
                "content": (f"Your previous reply was invalid ({last_err}). "
                            "Return ONE JSON object matching the schema, "
                            "scoring every criterion. JSON only."),
            })

    if ev is None:
        raise RuntimeError(
            f"Model returned invalid JSON after retries: {last_err}")

    ev.student_id = student_id

    # Rebuild sections from the SCHEME (authoritative), not from whatever the
    # model echoed back. This guarantees every criterion appears exactly once
    # with the correct name and max_marks; the model only supplies the
    # awarded_marks / comment / evidence, matched by name first, else by an
    # as-yet-unused positional section (so a missing criterion can never steal
    # another criterion's marks).
    def _norm(txt):
        return "".join(ch for ch in str(txt).lower() if ch.isalnum())

    # Relevance gate: a submission that implements a completely different
    # application than the one asked for scores zero on every criterion,
    # regardless of the per-section marks the model may have produced.
    off_topic = not ev.addresses_question

    by_name = {_norm(s.criterion): s for s in ev.sections}
    used = set()
    aligned, running = [], 0.0
    for i, c in enumerate(scheme["criteria"]):
        cap = float(c["max_marks"])
        m = by_name.get(_norm(c["criterion"]))
        if m is not None:
            used.add(id(m))
        elif i < len(ev.sections) and id(ev.sections[i]) not in used:
            # positional fallback, but only to a section not already matched
            m = ev.sections[i]
            used.add(id(m))
        if off_topic:
            awarded = 0.0
            comment = ("Zero: the submission does not implement the requested "
                       "application. " + (ev.relevance_reason or ""))
            evidence = (m.evidence if m is not None else [EvidenceItem(
                file="(none)", lines="none",
                code_quote="<feature not found>",
                explanation="Submission is off-topic for this exam.")])
            aligned.append(SectionScore(
                criterion=c["criterion"], max_marks=cap,
                awarded_marks=awarded, comment=comment.strip(),
                evidence=evidence))
            running += awarded
            continue
        awarded = max(0.0, min(float(m.awarded_marks), cap)) if m else 0.0
        if m is not None:
            comment = m.comment
            evidence = m.evidence
        else:
            comment = "Not evaluated by the model."
            evidence = [EvidenceItem(
                file="(none)", lines="none",
                code_quote="<feature not found>",
                explanation="No matching section returned for this criterion.")]
        aligned.append(SectionScore(
            criterion=c["criterion"],
            max_marks=cap,
            awarded_marks=awarded,
            comment=comment,
            evidence=evidence,
        ))
        running += awarded
    ev.sections = aligned
    ev.total_marks = running
    ev.max_total = scheme_max_total(scheme)
    if off_topic:
        ev.overall_comments = (
            "Score 0 — the submission does not address the exam question. "
            + (ev.relevance_reason or "The code implements a different "
               "application than the one requested."))
    return ev


def report_text(ev: Evaluation) -> str:
    lines = [f"Student Id: {ev.student_id}",
             f"Total Marks: {ev.total_marks:g} / {ev.max_total:g}", ""]
    for i, s in enumerate(ev.sections, 1):
        lines.append(f"Section {i}: {s.criterion}")
        lines.append(f"  Marks Awarded: {s.awarded_marks:g} out of {s.max_marks:g}")
        lines.append(f"  Comment: {s.comment}")
        lines.append("  Evidence:")
        for p in evidence_to_text(s.evidence).split("\n"):
            if p.strip():
                lines.append(f"    * {p.strip()}")
        lines.append("")
    lines.append(f"Overall: {ev.overall_comments}")
    return "\n".join(lines)


# ------------------------------------------------------------------ UI
st.set_page_config(page_title="Sunbeam Lab Evaluator", page_icon="📝")
st.title("Sunbeam Lab Evaluator")

tab_exam, tab_submit, tab_result = st.tabs(
    ["Exam Info", "Submit Assignment", "Check Result"])

# ---- Tab 0: Exam Info (read-only, loaded from marking_scheme.json) ----
with tab_exam:
    st.caption(f"The exam question and marking scheme are loaded from "
               f"`{os.path.basename(SCHEME_PATH)}` (set via the MARKING_SCHEME "
               "env var) and are not editable from the UI. Every submission is "
               "graded against this scheme.")
    try:
        exam = load_exam()
    except (OSError, ValueError, json.JSONDecodeError) as e:
        st.error(f"Could not load marking_scheme.json: {e}")
        st.stop()

    st.subheader(exam["scheme"]["exam_title"])

    st.markdown("**Exam Question**")
    st.text(exam["question"] or "(no question text provided)")

    st.markdown("**Marking Scheme**")
    st.metric("Total Marks", f"{scheme_max_total(exam['scheme']):g}")
    st.dataframe(
        pd.DataFrame([{"Criterion": c["criterion"],
                       "Max Marks": c["max_marks"],
                       "Description": c["description"]}
                      for c in exam["scheme"]["criteria"]]),
        use_container_width=True, hide_index=True)

# ---- Tab 1: Submit ----
with tab_submit:
    roll = st.text_input("Roll Number", key="submit_roll")
    email = st.text_input("Email ID", key="submit_email")
    up = st.file_uploader("Upload Implementation ZIP", type=["zip"],
                          key="submit_zip")

    if st.button("Submit Code", type="primary"):
        if not roll.strip():
            st.error("Please enter a Roll Number.")
        elif up is None:
            st.error("Please upload a .zip file.")
        else:
            save_submission(roll.strip(), email.strip(),
                            up.getvalue(), up.name)
            st.success(f"Submission received for Roll No {roll.strip()}. "
                       "Go to 'Check Result' to get evaluated.")

# ---- Tab 2: Check Result ----
with tab_result:
    roll_q = st.text_input("Roll Number", key="result_roll")

    if st.button("Check Result"):
        if not roll_q.strip():
            st.error("Please enter a Roll Number.")
        else:
            sub = get_submission(roll_q.strip())
            if sub is None:
                st.error(f"No submission found for Roll No {roll_q.strip()}.")
            else:
                ev = None
                # evaluate now if not already done
                if sub["status"] != "COMPLETED" or not sub["result_json"]:
                    with st.spinner("Evaluating submission..."):
                        bundle, files = read_zip_bytes(sub["zip_blob"])
                        if not bundle.strip():
                            st.error("Stored zip is empty or invalid.")
                            st.stop()
                        try:
                            exam = load_exam()
                            ev = evaluate(sub["roll_no"], bundle, files,
                                          exam["question"], exam["scheme"])
                        except Exception as e:
                            st.error(f"Evaluation failed: {e}")
                            st.info("Click Check Result again to retry, or use "
                                    "a larger/more reliable model in MODEL.")
                            st.stop()
                        save_result(sub["roll_no"], ev)
                else:
                    ev = Evaluation.model_validate_json(sub["result_json"])

                st.write(f"Submission of {sub['roll_no']} done at "
                         f"{sub['submitted_at']}")
                st.write("Status: COMPLETED")
                st.write(f"Total Marks: {ev.total_marks:g} / {ev.max_total:g}")

                st.markdown("### Report")
                st.text(report_text(ev))

                st.markdown("### Section-wise Table")
                df = pd.DataFrame([{
                    "Criterion": s.criterion,
                    "Awarded": s.awarded_marks,
                    "Max": s.max_marks,
                    "Comment": s.comment,
                    "Evidence": evidence_to_text(s.evidence),
                } for s in ev.sections])
                st.dataframe(df, use_container_width=True, hide_index=True)

                st.download_button(
                    "⬇️ Download report (.txt)",
                    report_text(ev).encode("utf-8"),
                    file_name=f"{ev.student_id}_report.txt",
                    mime="text/plain")