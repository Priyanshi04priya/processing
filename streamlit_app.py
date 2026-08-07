"""
Streamlit frontend for the AI Document Query Engine.

Talks to the FastAPI backend (no separate backend logic here).
Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import time

import requests
import streamlit as st

st.set_page_config(page_title="AI Document Query Engine", page_icon="📄", layout="wide")

API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000")

st.title("AI Document Query Engine")
st.caption(
    "Upload PDF / DOCX / EML → auto-detect Legal · Insurance · HR · Finance → "
    "RAG answers from Analyst + Auditor personas."
)

st.info(
    "**Without an OpenAI API key** the app still searches your documents and shows "
    "the best matching excerpts (demo mode). "
    "For full GPT explanations, add `OPENAI_API_KEY` to your `.env` file and restart the API."
)

with st.sidebar.expander("What are sample/test files?"):
    st.markdown(
        """
**`sample_docs/`** — example documents to try the app:
- `hr_policy.eml` — sample HR email
- `sample_service_agreement.docx` — sample legal contract

**`tests/`** — automated unit tests for developers (`pytest`).  
They are **not** used by the Streamlit UI. You can ignore them while learning.
"""
    )

with st.form("query_form"):
    uploaded = st.file_uploader(
        "Documents",
        type=["pdf", "docx", "eml", "doc"],
        accept_multiple_files=True,
        help="PDF, DOCX, or EML files",
    )
    question = st.text_area(
        "Your question",
        placeholder="e.g. What are the termination clauses and notice periods?",
        height=100,
    )
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)


def check_api() -> dict:
    resp = requests.get(f"{API_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


def submit_job(files, question: str) -> str:
    multipart = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in files
    ]
    # Large PDFs + first-time model warm-up can be slow — use a long timeout
    resp = requests.post(
        f"{API_URL}/jobs",
        data={"question": question},
        files=multipart,
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["job_id"]


def poll_job(job_id: str, timeout_s: int = 900) -> dict:
    """Poll GET /jobs/{id} until completed / failed or timeout."""
    start = time.time()
    placeholder = st.empty()
    while time.time() - start < timeout_s:
        resp = requests.get(f"{API_URL}/jobs/{job_id}", timeout=60)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status", "unknown")
        elapsed = int(time.time() - start)
        placeholder.info(f"Job `{job_id}` → **{status}** ({elapsed}s)")
        if status in {"completed", "failed"}:
            return data
        time.sleep(2)
    raise TimeoutError(
        "Timed out waiting for the job. First run can take several minutes "
        "while embedding models download. Check the API terminal for errors."
    )


def render_persona(title: str, persona: dict | None) -> None:
    if not persona:
        st.warning(f"No {title} answer.")
        return

    conf = float(persona.get("confidence") or 0)
    st.subheader(title)
    st.metric("Confidence", f"{conf:.0%}")
    # Markdown so demo-mode headings/bold render nicely
    st.markdown(persona.get("answer") or "—")

    just = persona.get("justification") or []
    if just:
        with st.expander("Step-by-step justification", expanded=True):
            for i, step in enumerate(just, 1):
                st.markdown(f"{i}. {step}")

    cites = persona.get("citations") or []
    if cites:
        with st.expander(f"Citations / source excerpts ({len(cites)})", expanded=True):
            for c in cites:
                st.markdown(
                    f"**{c.get('source', 'unknown')}** "
                    f"(score {float(c.get('score') or 0):.3f})"
                )
                st.code(c.get("clause") or "", language=None)


if submitted:
    if not uploaded:
        st.error("Please upload at least one document.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        try:
            with st.spinner("Checking API..."):
                health = check_api()
            st.caption(
                f"API ok · sync_jobs={health.get('sync_jobs')} · "
                f"uploads={health.get('upload_dir')}"
            )

            with st.spinner("Uploading and queueing job..."):
                job_id = submit_job(uploaded, question.strip())
            st.success(f"Queued job `{job_id}`")

            with st.spinner(
                "Running RAG pipeline… first run may download models (2–5 min)."
            ):
                payload = poll_job(job_id)

            result = payload.get("result") or {}
            if result.get("status") == "failed" or payload.get("status") == "failed":
                st.error(result.get("error") or "Job failed.")
            else:
                meta = result.get("metadata") or {}
                cols = st.columns(4)
                cols[0].metric("Domain", result.get("domain") or "—")
                cols[1].metric("Chunks indexed", meta.get("num_indexed", "—"))
                cols[2].metric("Ranked hits", meta.get("num_ranked_hits", "—"))
                cols[3].metric("Correction loops", meta.get("correction_loop", 0))

                if meta.get("sub_queries"):
                    with st.expander("Sub-queries used"):
                        for q in meta["sub_queries"]:
                            st.markdown(f"- {q}")

                left, right = st.columns(2)
                with left:
                    render_persona("Analyst", result.get("analyst"))
                with right:
                    render_persona("Auditor", result.get("auditor"))

                with st.expander("Raw JSON result"):
                    st.json(result)

        except requests.exceptions.ConnectionError:
            st.error(
                f"Cannot reach API at `{API_URL}`.\n\n"
                "Start FastAPI first:\n"
                "`uvicorn app.main:app --reload --port 8000`"
            )
        except requests.exceptions.ReadTimeout:
            st.error(
                "API timed out.\n\n"
                "1. Make sure Qdrant is running (`docker compose up -d`)\n"
                "2. First run downloads AI models — wait and retry\n"
                "3. Check the uvicorn terminal for errors\n"
                "4. In `.env` keep `SYNC_JOBS=true` (default) so Celery is not required"
            )
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
