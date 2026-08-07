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


def submit_job(files, question: str) -> str:
    multipart = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in files
    ]
    resp = requests.post(
        f"{API_URL}/jobs",
        data={"question": question},
        files=multipart,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["job_id"]


def poll_job(job_id: str, timeout_s: int = 300) -> dict:
    """Poll GET /jobs/{id} until completed / failed or timeout."""
    start = time.time()
    placeholder = st.empty()
    while time.time() - start < timeout_s:
        resp = requests.get(f"{API_URL}/jobs/{job_id}", timeout=30)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status", "unknown")
        placeholder.info(f"Job `{job_id}` → **{status}**")
        if status in {"completed", "failed"}:
            return data
        time.sleep(2)
    raise TimeoutError("Timed out waiting for the job to finish.")


def render_persona(title: str, persona: dict | None) -> None:
    if not persona:
        st.warning(f"No {title} answer.")
        return

    conf = float(persona.get("confidence") or 0)
    st.subheader(title)
    st.metric("Confidence", f"{conf:.0%}")
    st.write(persona.get("answer") or "—")

    just = persona.get("justification") or []
    if just:
        with st.expander("Step-by-step justification"):
            for i, step in enumerate(just, 1):
                st.markdown(f"{i}. {step}")

    cites = persona.get("citations") or []
    if cites:
        with st.expander(f"Citations ({len(cites)})"):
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
            with st.spinner("Uploading and queueing job..."):
                job_id = submit_job(uploaded, question.strip())
            st.success(f"Queued job `{job_id}`")

            with st.spinner("Running 8-node RAG pipeline (this may take a minute)..."):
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
                f"Cannot reach API at `{API_URL}`. "
                "Start FastAPI with: `uvicorn app.main:app --reload`"
            )
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
