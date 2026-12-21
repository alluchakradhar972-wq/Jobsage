"""JobSage Streamlit app. Run from the project folder with:  streamlit run app.py"""

import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import text

import jobsage_core as jc

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="JobSage", layout="wide")
st.title("JobSage")
st.caption(
    "A conversational job-matching agent: hybrid search over SQL Server and a vector index, "
    "with every recommendation checked against the database."
)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def run_with_trace(message: str, thread_id: str):
    """Run the agent and also collect which tools it called."""
    result = jc.get_agent().invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    ans = jc.fix_details(result["structured_response"])
    msgs = result["messages"]
    last_human = max(i for i, m in enumerate(msgs) if m.type == "human")
    trace = []
    for m in msgs[last_human + 1 :]:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                trace.append(f"{tc['name']}({json.dumps(tc['args'])})")
    jc.log_message("user", message)
    jc.log_message("assistant", ans.message)
    return ans, trace


def render_card(msg_index: int, m: dict):
    with st.container(border=True):
        status = "Verified in database" if m["verified"] else "Not found in database"
        st.markdown(
            f"**{m['title']}** at {m['company']}  \n{status} | match score {m['score']:.2f}"
        )
        for r in m["reasons"]:
            st.markdown(f"- {r}")
        if m["missing"]:
            st.caption("Skills you could add: " + ", ".join(m["missing"]))
        if st.button("Save job", key=f"save-{msg_index}-{m['job_id']}"):
            st.toast(jc.save_job.invoke({"job_id": m["job_id"]}))


def render_message(i: int, msg: dict):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("filters"):
                st.caption(msg["filters"])
            q = msg.get("question")
            if q and q.strip().rstrip("?").lower() not in msg["content"].lower():
                st.info(q)
            for m in msg.get("matches", []):
                render_card(i, m)
            if msg.get("trace"):
                with st.expander("Agent trace (tools called)"):
                    for t in msg["trace"]:
                        st.code(t, language=None)


# --------------------------------------------------------------------------
# Sidebar: profile editor
# --------------------------------------------------------------------------
prof = jc.get_profile()
with st.sidebar:
    st.header("Your profile")
    st.caption("The agent also fills this in when you tell it about yourself.")
    with st.form("profile_form"):
        skills = st.text_input(
            "Skills (comma-separated)", value=prof.get("skills") or ""
        )
        exp = st.number_input(
            "Years of experience",
            min_value=0,
            max_value=40,
            step=1,
            value=prof.get("experience_years"),
            placeholder="not set",
        )
        salary_lpa = st.number_input(
            "Minimum salary (LPA)",
            min_value=0.0,
            step=0.5,
            format="%.1f",
            value=(prof["min_salary"] / 100000) if prof.get("min_salary") else None,
            placeholder="not set",
        )
        remote = st.checkbox("Remote only", value=bool(prof.get("remote_pref")))
        saved = st.form_submit_button("Save profile")
    if saved:
        with jc.engine.begin() as conn:
            conn.execute(
                text("""UPDATE dbo.user_profiles
                SET skills = :s, experience_years = :e, min_salary = :m, remote_pref = :r,
                    updated_at = SYSUTCDATETIME()
                WHERE id = :u"""),
                {
                    "s": skills.strip() or None,
                    "e": int(exp) if exp is not None else None,
                    "m": int(round(salary_lpa * 100000)) if salary_lpa else None,
                    "r": int(remote),
                    "u": jc.current_user_id(),
                },
            )
        st.rerun()

    col1, col2 = st.columns(2)
    if col1.button("New chat"):
        st.session_state.messages = []
        st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
        st.rerun()
    if col2.button("Clear profile"):
        jc.reset_demo_profile()
        st.rerun()

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_chat, tab_saved, tab_evals = st.tabs(["Chat", "Saved jobs", "Evals"])

with tab_chat:
    if not st.session_state.messages:
        st.markdown(
            "Tell me about yourself and what you are looking for. For example: "
            "*I know Python and SQL, have 1 year of experience and want a remote data role "
            "paying at least 12 LPA.*"
        )
    for i, msg in enumerate(st.session_state.messages):
        render_message(i, msg)

    user_text = st.chat_input("Describe the job you want")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        try:
            with st.spinner("Searching..."):
                ans, trace = run_with_trace(user_text, st.session_state.thread_id)
            flags = jc.verify_matches(ans.matches)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": ans.message,
                    "filters": jc.filters_line(),
                    "question": ans.clarifying_question,
                    "trace": trace,
                    "matches": [
                        {
                            "job_id": m.job_id,
                            "title": m.title,
                            "company": m.company,
                            "score": m.score,
                            "reasons": m.reasons,
                            "missing": m.missing_skills,
                            "verified": ok,
                        }
                        for m, ok in zip(ans.matches, flags)
                    ],
                }
            )
        except Exception as e:
            st.session_state.messages.pop()
            st.error(
                "Something went wrong (often a rate limit on the free API tier). "
                "Wait a minute and try again."
            )
            st.caption(str(e)[:300])
        else:
            st.rerun()

with tab_saved:
    saved_df = pd.read_sql(
        text("""
        SELECT j.id, j.title, j.company, j.location, j.remote_flag,
               j.salary_min, j.salary_max, j.experience_min, j.experience_max, s.saved_at
        FROM dbo.saved_jobs s JOIN dbo.jobs j ON j.id = s.job_id
        WHERE s.user_id = :u ORDER BY s.saved_at DESC"""),
        jc.engine,
        params={"u": jc.current_user_id()},
    )
    if saved_df.empty:
        st.info("No saved jobs yet. Use the Save job button on a recommendation.")
    else:
        view = pd.DataFrame(
            {
                "Job id": saved_df["id"],
                "Title": saved_df["title"],
                "Company": saved_df["company"],
                "Location": saved_df["location"],
                "Remote": saved_df["remote_flag"].astype(bool),
                "Pay (LPA)": saved_df["salary_min"].div(100000).round(1).astype(str)
                + " - "
                + saved_df["salary_max"].div(100000).round(1).astype(str),
                "Experience (yrs)": saved_df["experience_min"].astype(str)
                + " - "
                + saved_df["experience_max"].astype(str),
                "Saved at": saved_df["saved_at"],
            }
        )
        st.dataframe(view, hide_index=True, use_container_width=True)

with tab_evals:
    st.subheader("Retrieval: semantic-only vs hybrid")
    res_path = APP_DIR / "eval_results.csv"
    if res_path.exists():
        res = pd.read_csv(res_path, index_col=0)
        st.dataframe(res)
        st.bar_chart(res.T)
    else:
        st.info(
            "eval_results.csv not found. Run the evaluation cell in the notebook first."
        )
    st.markdown(
        "- Ground truth is a proxy: expected jobs are those whose titles contain role keywords and "
        "that pass the filters, so unusual titles count as misses.\n"
        "- Ranking weights were tuned on these same 20 queries, so the numbers are a little optimistic.\n"
        "- Hybrid applies the SQL filters first, so 100% filter compliance is by design; "
        "recall and MRR are the fairer comparison."
    )

    st.subheader("Answer groundedness (LLM judge plus SQL check)")
    judge_path = APP_DIR / "judge_results_v2.csv"
    if judge_path.exists():
        jd = pd.read_csv(judge_path)
        c1, c2 = st.columns(2)
        c1.metric("Mean judge score (1-5)", round(jd["judge_score"].mean(), 2))
        verified = jd["sql_verified"].dropna()
        c2.metric(
            "Recommended jobs verified in SQL",
            f"{verified.mean():.0%}" if len(verified) else "n/a",
        )
        st.dataframe(
            jd[["prompt", "judge_score", "sql_verified", "n_matches", "unsupported"]],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Measured in the notebook. Re-run the judge cell after any prompt change."
        )
    else:
        st.info(
            "judge_results_v2.csv not found. Run the judge cell in the notebook first."
        )
