# Sunbeam Lab Evaluator — Evaluate Assistant

An offline, Gen-AI powered assistant that automatically evaluates batches of student programming submissions against a marking scheme using a **local Large Language Model (LLM)** through **Ollama** (`qwen2.5-coder`). Students upload their assignment ZIP files, and the system evaluates them based on the provided marking scheme, awarding section-wise marks with evidence-based comments and supporting code references.

The application runs completely offline, ensuring **privacy, consistency, and zero API cost**.

---

# Architecture (Mermaid)

```mermaid
flowchart TD

    A[Exam Question & Marking Scheme<br/>marking_scheme.json]

    B[Student Submission<br/>ZIP File]

    C[Submit Assignment]

    D[(SQLite Database)]

    E[Retrieve Submission]

    F[Preprocessing Engine<br/>Extract ZIP<br/>Read Source Files<br/>Add Line Numbers]

    G[Prompt Builder]

    H[Ollama Local LLM<br/>qwen2.5-coder]

    I[JSON Validation<br/>Pydantic]

    J[Evaluation Alignment<br/>Clamp Marks<br/>Recalculate Total]

    K[Store Evaluation]

    L[Evaluation Report]

    M[Section-wise Marks]

    N[Evidence & Comments]

    O[Download TXT Report]

    B --> C
    C --> D

    D --> E

    A --> G

    E --> F

    F --> G

    G --> H

    H --> I

    I --> J

    J --> K

    K --> L

    L --> M
    L --> N
    L --> O
```

---

# Project Plan

1. Store the examination question and marking scheme in an external JSON file so the evaluation engine can be reused for different practical examinations without changing application code.

2. Store every submitted ZIP file inside a local SQLite database using the student's roll number as the unique identifier. Evaluation is performed only when requested and cached for future access.

3. Generate an evidence-based evaluation prompt by combining the exam question, marking scheme, and student's source code with line numbers before sending it to the local LLM.

4. Validate every LLM response using a predefined Pydantic schema, align the returned marks with the official marking scheme, clamp invalid scores, and recalculate totals for consistency.

5. Provide separate interfaces for viewing exam information, submitting assignments, and checking evaluation results, along with downloadable evaluation reports.

---

# Actual Implementation Steps

1. Load the application configuration and parse the external `marking_scheme.json` file containing the exam question, title, and evaluation criteria.

2. Initialize the local SQLite database (`submissions.db`) and create the submissions table if it does not already exist.

3. Implement the **Submit Assignment** page to collect the student's roll number, email address, and ZIP file, then store the uploaded submission inside the database.

4. Implement the **Check Result** page to retrieve student submissions using the roll number. Return cached evaluations immediately if already available.

5. Extract the uploaded ZIP file into a temporary working directory, validate its contents, ignore unnecessary folders (such as `node_modules`, `.git`, `venv`, etc.), and collect relevant source-code files.

6. Prefix every source-code line with line numbers so that the AI model can produce precise evidence using file names and line references.

7. Construct a structured evaluation prompt containing the exam question, marking scheme, and processed student code, requesting section-wise marks, evaluator comments, and evidence in JSON format.

8. Invoke the local **Ollama** model (`qwen2.5-coder`) with deterministic settings (temperature = 0) and a strict JSON schema generated from Pydantic to ensure consistent output.

9. Validate the returned JSON, retry if necessary, align every evaluated criterion with the official marking scheme, clamp awarded marks within valid limits, fill missing criteria with zero marks, and compute the final score.

10. Store the completed evaluation inside SQLite and display the final report, including total marks, section-wise evaluation, supporting evidence, evaluator comments, and a downloadable text report.

---
