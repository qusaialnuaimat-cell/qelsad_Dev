"""
QlSAD Job Queue Monitor — Streamlit Page (Phase 6)
====================================================
Real-time monitoring dashboard for all background Celery tasks:
  - Submit LAS, SEG-Y, PDF, and RAG ingestion jobs via file upload
  - Live job status table with auto-refresh
  - SSE-based real-time progress bars
  - Queue depth and worker health metrics
  - Job log and result inspection
  - Job revocation
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import base64
import json
import time
from typing import Any

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Job Queue — QlSAD",
    page_icon="⚡",
    layout="wide",
)

st.markdown("""
## ⚡ Async Job Queue Monitor
##### Submit background jobs · Track progress · Inspect results
""")
st.divider()

# ---------------------------------------------------------------------------
# Celery availability check
# ---------------------------------------------------------------------------
def _celery_available() -> bool:
    try:
        from backend.workers.celery_app import celery_app
        celery_app.control.inspect(timeout=1.0).ping()
        return True
    except Exception:
        return False

def _redis_available() -> bool:
    try:
        from backend.cache.redis_client import get_sync_redis
        redis = get_sync_redis()
        redis._get_client().ping()
        return True
    except Exception:
        return False

# Status badges
col_r, col_c, col_s = st.columns(3)
redis_ok = _redis_available()
celery_ok = _celery_available()

col_r.metric(
    "Redis",
    "🟢 Connected" if redis_ok else "🔴 Disconnected",
    help="Redis broker and result backend status",
)
col_c.metric(
    "Celery Workers",
    "🟢 Online" if celery_ok else "🔴 Offline",
    help="At least one Celery worker must be running",
)
col_s.metric(
    "API Backend",
    "🟢 Running",
    help="FastAPI backend status",
)

if not redis_ok or not celery_ok:
    st.warning(
        "⚠️ **Worker infrastructure not fully available.**\n\n"
        "Start Redis and Celery workers:\n"
        "```bash\n"
        "# Terminal 1 — Redis\n"
        "redis-server\n\n"
        "# Terminal 2 — Celery workers\n"
        "celery -A backend.workers.celery_app worker "
        "-Q qlsad.critical,qlsad.high,qlsad.default,qlsad.bulk,qlsad.rag "
        "--loglevel=info -c 4\n"
        "```\n\n"
        "Jobs can still be submitted — they will queue and execute when workers come online."
    )

st.divider()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "submitted_jobs" not in st.session_state:
    st.session_state["submitted_jobs"] = []   # list of {task_id, type, filename, submitted_at}
if "auto_refresh" not in st.session_state:
    st.session_state["auto_refresh"] = False

# ---------------------------------------------------------------------------
# Main layout — two columns
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1, 2])

# ============================================================
# LEFT — Job submission panel
# ============================================================
with left_col:
    st.subheader("📤 Submit Job")

    job_type = st.selectbox(
        "Job type",
        ["LAS Parse", "SEG-Y Ingest", "PDF Extract", "PDF → RAG Ingest"],
        key="job_type_select",
    )

    upload_key = f"upload_{job_type.replace(' ', '_').lower()}"
    accepted = {
        "LAS Parse": ["las", "las2"],
        "SEG-Y Ingest": ["segy", "sgy", "seg"],
        "PDF Extract": ["pdf"],
        "PDF → RAG Ingest": ["pdf"],
    }[job_type]

    uploaded_file = st.file_uploader(
        f"Upload file ({', '.join(accepted)})",
        type=accepted,
        key=upload_key,
    )

    # Job-specific parameters
    st.markdown("**Parameters**")
    params: dict[str, Any] = {}

    if job_type == "LAS Parse":
        params["basin"] = st.selectbox("Basin", ["SIRTE", "MURZUQ", "GHADAMES"], key="p_basin")
        params["normalize"] = st.checkbox("Normalise & despike", True, key="p_norm")
        params["run_petro"] = st.checkbox("Also run petrophysics", False, key="p_petro")
        if params["run_petro"]:
            params["lithology"] = st.radio("Lithology", ["carbonate", "clastic"],
                                             horizontal=True, key="p_lith")
    elif job_type == "SEG-Y Ingest":
        params["load_data"] = st.checkbox("Load trace data", False, key="p_load")
        params["max_traces"] = st.number_input("Max traces (0=all)", 0, 500_000, 5000,
                                                key="p_maxtrc")
    elif job_type == "PDF Extract":
        params["max_pages"] = st.number_input("Max pages (0=all)", 0, 500, 0, key="p_maxpg")
    elif job_type == "PDF → RAG Ingest":
        params["max_pages"] = st.number_input("Max pages (0=all)", 0, 500, 0, key="p_maxpg2")

    submit_btn = st.button("🚀 Submit Job", type="primary",
                            use_container_width=True, disabled=uploaded_file is None)

    if submit_btn and uploaded_file is not None:
        with st.spinner("Submitting job to queue…"):
            try:
                content = uploaded_file.read()
                b64_content = base64.b64encode(content).decode()
                filename = uploaded_file.name

                task_id = None

                if job_type == "LAS Parse":
                    from backend.workers.tasks.las_tasks import parse_las_file_task
                    from backend.workers.celery_app import QUEUE_HIGH
                    result = parse_las_file_task.apply_async(
                        args=[b64_content, filename],
                        kwargs={
                            "basin": params["basin"],
                            "normalize": params["normalize"],
                        },
                        queue=QUEUE_HIGH,
                    )
                    task_id = result.id

                elif job_type == "SEG-Y Ingest":
                    from backend.workers.tasks.seismic_tasks import ingest_segy_task
                    from backend.workers.celery_app import QUEUE_BULK
                    max_tr = int(params["max_traces"]) or None
                    result = ingest_segy_task.apply_async(
                        args=[b64_content, filename],
                        kwargs={"load_data": params["load_data"],
                                "max_traces": max_tr},
                        queue=QUEUE_BULK,
                    )
                    task_id = result.id

                elif job_type in ("PDF Extract", "PDF → RAG Ingest"):
                    max_pg = int(params["max_pages"]) or None
                    if job_type == "PDF → RAG Ingest":
                        from backend.workers.tasks.pdf_tasks import ingest_document_rag_task
                        from backend.workers.celery_app import QUEUE_RAG
                        result = ingest_document_rag_task.apply_async(
                            args=[b64_content, filename],
                            kwargs={"max_pages": max_pg},
                            queue=QUEUE_RAG,
                        )
                    else:
                        from backend.workers.tasks.pdf_tasks import extract_pdf_task
                        from backend.workers.celery_app import QUEUE_DEFAULT
                        result = extract_pdf_task.apply_async(
                            args=[b64_content, filename],
                            kwargs={"max_pages": max_pg},
                            queue=QUEUE_DEFAULT,
                        )
                    task_id = result.id

                if task_id:
                    # Register in job registry
                    try:
                        from backend.workers.monitoring import JobRegistry
                        asyncio.run(JobRegistry().register(
                            task_id,
                            task_type=job_type.lower().replace(" ", "_").replace("→", "to"),
                            metadata={"filename": filename},
                        ))
                    except Exception:
                        pass

                    st.session_state["submitted_jobs"].insert(0, {
                        "task_id": task_id,
                        "type": job_type,
                        "filename": filename,
                        "submitted_at": time.time(),
                    })
                    st.success(f"✅ Job submitted!\n\n**Task ID:** `{task_id}`")

            except Exception as exc:
                st.error(f"Submission failed: {exc}")
                import traceback
                st.code(traceback.format_exc())

    st.divider()
    st.subheader("⚙️ Options")
    auto_refresh = st.checkbox("Auto-refresh every 3 s", value=st.session_state["auto_refresh"])
    st.session_state["auto_refresh"] = auto_refresh

    if st.button("🗑️ Clear completed jobs", use_container_width=True):
        st.session_state["submitted_jobs"] = [
            j for j in st.session_state["submitted_jobs"]
            if _get_job_state(j["task_id"]) not in ("SUCCESS", "FAILURE", "REVOKED")
        ]
        st.rerun()

# ============================================================
# RIGHT — Job status panel
# ============================================================
with right_col:
    tab_active, tab_metrics, tab_inspect = st.tabs([
        "📋 Active Jobs", "📊 Queue Metrics", "🔍 Inspect Job"
    ])

    # ---- Active Jobs ----
    with tab_active:
        st.subheader("Recent Jobs")

        if not st.session_state["submitted_jobs"]:
            st.info("No jobs submitted yet. Use the panel on the left to submit a job.")
        else:
            # Build status table
            rows = []
            for job in st.session_state["submitted_jobs"][:30]:
                state, pct, desc = _get_job_full_status(job["task_id"])
                elapsed = time.time() - job["submitted_at"]
                rows.append({
                    "Task ID": job["task_id"][:16] + "…",
                    "Type": job["type"],
                    "File": job["filename"][:30],
                    "State": _state_badge(state),
                    "Progress": f"{pct:.0f}%",
                    "Description": desc[:40],
                    "Elapsed": f"{elapsed:.0f}s",
                })

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Progress bars for running jobs
            running_jobs = [
                j for j in st.session_state["submitted_jobs"]
                if _get_job_state(j["task_id"]) in ("STARTED", "PROGRESS", "PENDING")
            ]

            if running_jobs:
                st.divider()
                st.markdown("**Live Progress**")
                for job in running_jobs[:5]:
                    state, pct, desc = _get_job_full_status(job["task_id"])
                    label = f"{job['filename']} ({job['type']})"
                    st.caption(f"🔄 {label}")
                    st.progress(int(pct) / 100, text=f"{pct:.0f}% — {desc}")

        if auto_refresh:
            time.sleep(3)
            st.rerun()

    # ---- Queue Metrics ----
    with tab_metrics:
        st.subheader("Queue & Worker Metrics")

        if st.button("🔄 Refresh Metrics"):
            st.rerun()

        try:
            from backend.workers.monitoring import MetricsCollector
            collector = MetricsCollector()

            with st.spinner("Querying workers…"):
                metrics = asyncio.run(collector.get_queue_metrics())
                worker_summary = asyncio.run(collector.get_worker_summary())

            # Worker fleet summary
            wc1, wc2 = st.columns(2)
            wc1.metric("Total workers", worker_summary.get("total_workers", 0))
            wc2.metric("Online workers", worker_summary.get("online_workers", 0))

            if worker_summary.get("workers"):
                st.markdown("**Worker details**")
                wd_rows = []
                for w in worker_summary["workers"]:
                    wd_rows.append({
                        "Hostname": w.get("hostname", "—"),
                        "Status": "🟢 Online" if w.get("status") == "online" else "🔴 Offline",
                        "Concurrency": w.get("concurrency", "—"),
                        "Total tasks": w.get("total_tasks", "—"),
                    })
                st.dataframe(pd.DataFrame(wd_rows), use_container_width=True, hide_index=True)

            st.divider()
            st.markdown("**Queue depths**")

            if metrics:
                q_names = [m.queue_name for m in metrics]
                q_active = [m.active_tasks for m in metrics]
                q_pending = [m.pending_tasks for m in metrics]

                fig_q = go.Figure(data=[
                    go.Bar(name="Active", x=q_names, y=q_active,
                           marker_color="#27ae60"),
                    go.Bar(name="Pending", x=q_names, y=q_pending,
                           marker_color="#3498db"),
                ])
                fig_q.update_layout(
                    barmode="stack",
                    height=300,
                    plot_bgcolor="#1a1a2e",
                    paper_bgcolor="#16213e",
                    font=dict(color="#e0e0e0"),
                    legend=dict(orientation="h"),
                    margin=dict(l=40, r=20, t=20, b=40),
                )
                st.plotly_chart(fig_q, use_container_width=True)

                metrics_rows = []
                for m in metrics:
                    metrics_rows.append({
                        "Queue": m.queue_name,
                        "Active": m.active_tasks,
                        "Pending": m.pending_tasks,
                        "Workers": m.workers_online,
                    })
                st.dataframe(pd.DataFrame(metrics_rows),
                             use_container_width=True, hide_index=True)

        except Exception as exc:
            st.warning(f"Could not fetch metrics: {exc}")
            st.caption("Start Celery workers to see live metrics.")

    # ---- Inspect ----
    with tab_inspect:
        st.subheader("Inspect Job Result")
        inspect_id = st.text_input(
            "Task ID",
            placeholder="Paste a task UUID from the Active Jobs tab…",
        )

        if inspect_id and st.button("🔍 Fetch Status"):
            try:
                from backend.workers.monitoring import TaskMonitor
                monitor = TaskMonitor()
                status_obj = asyncio.run(monitor.get_status(inspect_id.strip()))

                st.markdown(f"**State:** {_state_badge(status_obj.state)}")
                st.markdown(f"**Type:** `{status_obj.task_type or 'unknown'}`")
                st.markdown(f"**Queue:** `{status_obj.queue or 'unknown'}`")

                if status_obj.elapsed_s is not None:
                    st.markdown(f"**Elapsed:** {status_obj.elapsed_s:.1f} s")

                progress_val = int(min(status_obj.percent, 100))
                st.progress(progress_val / 100,
                            text=f"{progress_val}% — {status_obj.description}")

                if status_obj.error:
                    st.error(f"**Error:** {status_obj.error}")

                if status_obj.result:
                    st.success("✅ Job completed")
                    st.subheader("Result")
                    if isinstance(status_obj.result, dict):
                        # Show key summary metrics
                        res = status_obj.result
                        if "summary" in res:
                            st.json(res["summary"])
                        elif "reservoir_summary" in res:
                            rs = res["reservoir_summary"]
                            rc1, rc2, rc3 = st.columns(3)
                            rc1.metric("Net pay", f"{rs.get('net_pay_m', 0):.1f} m")
                            rc2.metric("N/G", f"{rs.get('net_to_gross', 0):.3f}")
                            rc3.metric("Avg PHIE", f"{rs.get('avg_phie_net', 0)*100:.1f}%")
                            with st.expander("Full result JSON"):
                                st.json(rs)
                        else:
                            st.json(res)
                    else:
                        st.write(status_obj.result)

                if not status_obj.is_terminal:
                    if st.button("⛔ Revoke this job", type="secondary"):
                        from backend.workers.monitoring import TaskMonitor
                        ok = asyncio.run(
                            TaskMonitor().revoke_task(inspect_id.strip())
                        )
                        st.success("Job revocation signal sent." if ok
                                   else "Failed to revoke job.")

            except Exception as exc:
                st.error(f"Failed to fetch status: {exc}")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_job_state(task_id: str) -> str:
    try:
        from celery.result import AsyncResult
        from backend.workers.celery_app import celery_app
        return AsyncResult(task_id, app=celery_app).state
    except Exception:
        return "UNKNOWN"


def _get_job_full_status(task_id: str) -> tuple[str, float, str]:
    """Return (state, percent, description)."""
    try:
        from celery.result import AsyncResult
        from backend.workers.celery_app import celery_app
        r = AsyncResult(task_id, app=celery_app)
        state = r.state
        meta = r.info or {}
        if state == "PROGRESS" and isinstance(meta, dict):
            return state, float(meta.get("percent", 0)), str(meta.get("description", ""))
        if state == "SUCCESS":
            return state, 100.0, "Complete"
        if state == "FAILURE":
            return state, 0.0, str(meta)[:60] if meta else "Failed"
        if state == "STARTED":
            return state, 5.0, "Running…"
        return state, 0.0, ""
    except Exception:
        return "UNKNOWN", 0.0, ""


def _state_badge(state: str) -> str:
    badges = {
        "PENDING":  "⏳ PENDING",
        "STARTED":  "🔄 STARTED",
        "PROGRESS": "🔄 PROGRESS",
        "SUCCESS":  "✅ SUCCESS",
        "FAILURE":  "❌ FAILURE",
        "REVOKED":  "⛔ REVOKED",
        "RETRY":    "🔁 RETRY",
        "UNKNOWN":  "❓ UNKNOWN",
    }
    return badges.get(state, f"❓ {state}")
