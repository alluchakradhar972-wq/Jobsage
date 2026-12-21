"""JobSage core: database, retrieval, tools and agent (final versions).

Usage in a notebook or in Streamlit:
    import jobsage_core as jc
    ans = jc.run_agent("Show me jobs that fit me", thread_id="demo-1")
    jc.print_answer(ans)
"""

import os
import json
import time
import urllib.parse
from datetime import date
from typing import List, Optional

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text, bindparam
from tenacity import retry, stop_after_attempt, wait_fixed

from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# --------------------------------------------------------------------------
# Config (override any of these in .env)
# --------------------------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
CHROMA_DIR = os.getenv(
    "CHROMA_DIR", os.path.join(os.path.expanduser("~"), "jobsage_chroma")
)
DB_NAME = "JobSage"


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
def make_engine(database: str = DB_NAME):
    conn_str = (
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={os.getenv('DB_SERVER')};DATABASE={database};"
        f"UID={os.getenv('DB_USER')};PWD={os.getenv('DB_PASSWORD')};"
        "TrustServerCertificate=yes;"
    )
    url = "mssql+pyodbc:///?odbc_connect=" + urllib.parse.quote_plus(conn_str)
    return create_engine(url, isolation_level="AUTOCOMMIT")


engine = make_engine()

_USER_ID = None


def current_user_id() -> int:
    """The demo user's id (created on first use)."""
    global _USER_ID
    if _USER_ID is None:
        with engine.begin() as conn:
            uid = conn.execute(
                text("SELECT id FROM dbo.user_profiles WHERE name = 'Demo User'")
            ).scalar()
            if uid is None:
                uid = conn.execute(
                    text(
                        "INSERT INTO dbo.user_profiles (name) OUTPUT INSERTED.id VALUES ('Demo User')"
                    )
                ).scalar()
        _USER_ID = int(uid)
    return _USER_ID


def get_profile() -> dict:
    with engine.connect() as conn:
        row = (
            conn.execute(
                text("SELECT * FROM dbo.user_profiles WHERE id = :u"),
                {"u": current_user_id()},
            )
            .mappings()
            .first()
        )
    return dict(row)


def reset_demo_profile():
    with engine.begin() as conn:
        conn.execute(
            text("""UPDATE dbo.user_profiles SET skills=NULL, experience_years=NULL,
            preferred_locations=NULL, min_salary=NULL, remote_pref=NULL, summary=NULL
            WHERE id = :u"""),
            {"u": current_user_id()},
        )


def split_skills(s) -> List[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def log_message(role: str, content: str):
    """Best-effort chat logging; never breaks the agent."""
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO dbo.chat_messages (user_id, role, content) "
                    "VALUES (:u, :r, :c)"
                ),
                {"u": current_user_id(), "r": role, "c": content},
            )
    except Exception:
        pass


# --------------------------------------------------------------------------
# Vector index (Chroma + Google embeddings), synced by content hash
# --------------------------------------------------------------------------
embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
vectorstore = Chroma(
    collection_name="jobs", embedding_function=embeddings, persist_directory=CHROMA_DIR
)


def load_active_jobs() -> pd.DataFrame:
    return pd.read_sql(
        text("""
        SELECT j.id, j.title, j.company, j.location, j.remote_flag, j.salary_min, j.salary_max,
               j.experience_min, j.experience_max, j.description, j.content_hash,
               STRING_AGG(s.name, ', ') AS skills
        FROM dbo.jobs j
        LEFT JOIN dbo.job_skills js ON js.job_id = j.id
        LEFT JOIN dbo.skills s ON s.id = js.skill_id
        WHERE j.is_active = 1
        GROUP BY j.id, j.title, j.company, j.location, j.remote_flag, j.salary_min, j.salary_max,
                 j.experience_min, j.experience_max, j.description, j.content_hash
    """),
        engine,
    )


def job_to_text(r) -> str:
    return (
        f"{r.title} at {r.company} ({r.location}). "
        f"Skills: {r.skills}. "
        f"Experience: {r.experience_min}-{r.experience_max} years. {r.description}"
    )


@retry(stop=stop_after_attempt(5), wait=wait_fixed(30))
def _add_batch(texts, metadatas, ids):
    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)


def sync_vector_index(batch_size: int = 40, pause: int = 35) -> dict:
    """Embed only new or changed jobs; remove vectors of inactive jobs."""
    jobs_df = load_active_jobs()
    stored = vectorstore.get(include=["metadatas"])
    stored_hash = {
        i: m.get("content_hash") for i, m in zip(stored["ids"], stored["metadatas"])
    }

    active_ids = {str(i) for i in jobs_df["id"]}
    to_embed = jobs_df[
        jobs_df.apply(lambda r: stored_hash.get(str(r.id)) != r.content_hash, axis=1)
    ]
    to_delete = [i for i in stored_hash if i not in active_ids]

    if to_delete:
        vectorstore.delete(ids=to_delete)

    total = len(to_embed)
    for start in range(0, total, batch_size):
        chunk = to_embed.iloc[start : start + batch_size]
        _add_batch(
            [job_to_text(r) for r in chunk.itertuples()],
            [
                {
                    "job_id": int(r.id),
                    "content_hash": r.content_hash,
                    "title": r.title,
                    "company": r.company,
                    "location": r.location,
                }
                for r in chunk.itertuples()
            ],
            [str(r.id) for r in chunk.itertuples()],
        )
        done = min(start + batch_size, total)
        print(f"  embedded {done}/{total}")
        if done < total:
            time.sleep(pause)
    return {
        "embedded": total,
        "deleted": len(to_delete),
        "unchanged": len(jobs_df) - total,
    }


# --------------------------------------------------------------------------
# Retrieval: semantic, SQL filters, hybrid
# --------------------------------------------------------------------------
def semantic_search(query: str, k: int = 10, job_ids=None) -> pd.DataFrame:
    """Vector search. If job_ids is given, only those jobs are searched."""
    if job_ids is not None and len(job_ids) == 0:
        return pd.DataFrame(columns=["job_id", "distance", "semantic"])
    kwargs = {}
    if job_ids is not None:
        kwargs["filter"] = {"job_id": {"$in": [int(i) for i in job_ids]}}
    results = vectorstore.similarity_search_with_score(query, k=k, **kwargs)
    return pd.DataFrame(
        [
            {"job_id": d.metadata["job_id"], "distance": s, "semantic": 1 / (1 + s)}
            for d, s in results
        ]
    )


def filter_jobs_sql(
    location=None, remote=None, min_salary=None, max_experience=None, skills=None
) -> pd.DataFrame:
    """Hard constraints in parameterised T-SQL."""
    sql = """
        SELECT j.id AS job_id, j.title, j.company, j.location, j.remote_flag,
               j.salary_min, j.salary_max, j.experience_min, j.experience_max, j.posted_at
        FROM dbo.jobs j
        WHERE j.is_active = 1
    """
    params = {}
    if location:
        sql += " AND j.location LIKE :loc"
        params["loc"] = f"%{location}%"
    if remote is not None:
        sql += " AND j.remote_flag = :remote"
        params["remote"] = int(remote)
    if min_salary:
        sql += " AND j.salary_max >= :min_salary"
        params["min_salary"] = int(min_salary)
    if max_experience is not None:
        sql += " AND j.experience_min <= :max_exp"
        params["max_exp"] = int(max_experience)
    if skills:
        sql += """ AND EXISTS (
            SELECT 1 FROM dbo.job_skills js JOIN dbo.skills s ON s.id = js.skill_id
            WHERE js.job_id = j.id AND s.name IN :skills)"""
        params["skills"] = list(skills)
        stmt = text(sql).bindparams(bindparam("skills", expanding=True))
    else:
        stmt = text(sql)
    return pd.read_sql(stmt, engine, params=params)


def get_job_skills(job_ids) -> dict:
    if len(job_ids) == 0:
        return {}
    stmt = text("""SELECT js.job_id, s.name FROM dbo.job_skills js
                   JOIN dbo.skills s ON s.id = js.skill_id
                   WHERE js.job_id IN :ids""").bindparams(
        bindparam("ids", expanding=True)
    )
    rows = pd.read_sql(stmt, engine, params={"ids": [int(i) for i in job_ids]})
    out = {}
    for r in rows.itertuples():
        out.setdefault(int(r.job_id), set()).add(r.name.lower())
    return out


def hybrid_components(query, pool_k=30, user_skills=None, **filters):
    cand = filter_jobs_sql(**filters)
    if cand.empty:
        return cand
    sem = semantic_search(
        query, k=min(len(cand), pool_k), job_ids=cand["job_id"].tolist()
    )
    df = cand.merge(sem, on="job_id")
    skill_map = get_job_skills(df["job_id"].tolist())
    user = {s.lower() for s in (user_skills or [])}
    df["skill_overlap"] = df["job_id"].apply(
        lambda i: len(user & skill_map.get(int(i), set())) / len(user) if user else 0.0
    )
    df["recency"] = df["posted_at"].apply(
        lambda d: max(0.0, 1 - (date.today() - pd.to_datetime(d).date()).days / 60)
    )
    return df


def rank_hybrid(df, weights=(0.7, 0.25, 0.05), normalize=True, k=5):
    if df.empty:
        return df
    df = df.copy()
    sem = df["semantic"]
    if normalize:
        spread = sem.max() - sem.min()
        df["sem_used"] = (sem - sem.min()) / spread if spread > 0 else 1.0
    else:
        df["sem_used"] = sem
    w_sem, w_skill, w_rec = weights
    df["score"] = (
        w_sem * df["sem_used"] + w_skill * df["skill_overlap"] + w_rec * df["recency"]
    )
    return df.sort_values("score", ascending=False).head(k)


def hybrid_search(
    query, k=5, user_skills=None, weights=(0.7, 0.25, 0.05), normalize=True, **filters
):
    """SQL filters first, semantic search inside the survivors, then rerank."""
    comps = hybrid_components(query, user_skills=user_skills, **filters)
    return rank_hybrid(comps, weights, normalize, k)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
@tool
def search_jobs(
    query: str,
    location: Optional[str] = None,
    remote: Optional[bool] = None,
    min_salary: Optional[int] = None,
    max_experience: Optional[int] = None,
    required_skills: Optional[List[str]] = None,
    k: int = 5,
) -> str:
    """Search active jobs. `query` is free text describing the kind of role.
    Optional hard filters: location (a city), remote (true/false), min_salary (annual INR;
    15 LPA = 1500000), max_experience (the candidate's years of experience), required_skills.
    Filters you leave out fall back to the user's saved profile (experience, salary floor,
    remote preference); the result reports which defaults were applied.
    Always call this before recommending any job."""
    prof = get_profile()
    applied = {}
    if max_experience is None and prof.get("experience_years") is not None:
        max_experience = int(prof["experience_years"])
        applied["max_experience"] = max_experience
    if min_salary is None and prof.get("min_salary"):
        min_salary = int(prof["min_salary"])
        applied["min_salary"] = min_salary
    if remote is None and prof.get("remote_pref"):
        remote = True
        applied["remote"] = True

    res = hybrid_search(
        query,
        k=k,
        user_skills=split_skills(prof.get("skills")),
        location=location,
        remote=remote,
        min_salary=min_salary,
        max_experience=max_experience,
        skills=required_skills,
    )
    if res.empty:
        return json.dumps(
            {
                "applied_profile_defaults": applied,
                "results": [],
                "note": "No jobs match these filters. Suggest relaxing one constraint.",
            }
        )
    skill_map = get_job_skills(res["job_id"].tolist())
    out = [
        {
            "job_id": int(r.job_id),
            "title": r.title,
            "company": r.company,
            "location": r.location,
            "remote": bool(r.remote_flag),
            "salary_range_inr": f"{int(r.salary_min):,}-{int(r.salary_max):,}",
            "experience_years": f"{int(r.experience_min)}-{int(r.experience_max)}",
            "skills": sorted(skill_map.get(int(r.job_id), [])),
            "score": round(float(r.score), 3),
        }
        for r in res.itertuples()
    ]
    return json.dumps({"applied_profile_defaults": applied, "results": out})


@tool
def get_job_details(job_id: int) -> str:
    """Get the full description and skills of one job by its job_id."""
    with engine.connect() as conn:
        row = (
            conn.execute(
                text("SELECT * FROM dbo.jobs WHERE id = :i AND is_active = 1"),
                {"i": job_id},
            )
            .mappings()
            .first()
        )
    if row is None:
        return "No active job with that id."
    return json.dumps(
        {
            "job_id": job_id,
            "title": row["title"],
            "company": row["company"],
            "location": row["location"],
            "remote": bool(row["remote_flag"]),
            "salary_range_inr": f"{row['salary_min']:,}-{row['salary_max']:,}",
            "experience_years": f"{row['experience_min']}-{row['experience_max']}",
            "skills": sorted(get_job_skills([job_id]).get(job_id, [])),
            "description": row["description"],
        }
    )


@tool
def explain_match(job_id: int) -> str:
    """Compare the user's saved profile with one job: matched skills, missing skills,
    experience fit, salary fit, remote fit. Use it to explain why a job suits (or not).
    """
    prof = get_profile()
    with engine.connect() as conn:
        job = (
            conn.execute(text("SELECT * FROM dbo.jobs WHERE id = :i"), {"i": job_id})
            .mappings()
            .first()
        )
    if job is None:
        return "No job with that id."
    job_sk = get_job_skills([job_id]).get(job_id, set())
    user_sk = {s.lower() for s in split_skills(prof.get("skills"))}
    exp = prof.get("experience_years")
    return json.dumps(
        {
            "matched_skills": sorted(user_sk & job_sk),
            "missing_skills": sorted(job_sk - user_sk),
            "experience_ok": None if exp is None else (job["experience_min"] <= exp),
            "job_wants_years": f"{job['experience_min']}-{job['experience_max']}",
            "user_years": exp,
            "salary_ok": (
                None
                if not prof.get("min_salary")
                else (job["salary_max"] >= prof["min_salary"])
            ),
            "job_is_remote": bool(job["remote_flag"]),
            "user_remote_pref": prof.get("remote_pref"),
        }
    )


@tool
def update_user_profile(
    skills: Optional[List[str]] = None,
    experience_years: Optional[int] = None,
    preferred_locations: Optional[List[str]] = None,
    min_salary: Optional[int] = None,
    remote_pref: Optional[bool] = None,
    summary: Optional[str] = None,
) -> str:
    """Save facts the user told us about themselves (skills, years of experience,
    preferred cities, minimum annual salary in INR, remote preference, short summary).
    Pass only the fields the user actually mentioned."""
    fields = {
        "skills": ", ".join(skills) if skills else None,
        "experience_years": experience_years,
        "preferred_locations": (
            ", ".join(preferred_locations) if preferred_locations else None
        ),
        "min_salary": min_salary,
        "remote_pref": None if remote_pref is None else int(remote_pref),
        "summary": summary,
    }
    fields = {k: v for k, v in fields.items() if v is not None}
    if not fields:
        return "Nothing to update."
    sets = ", ".join(f"{k} = :{k}" for k in fields) + ", updated_at = SYSUTCDATETIME()"
    with engine.begin() as conn:
        conn.execute(
            text(f"UPDATE dbo.user_profiles SET {sets} WHERE id = :uid"),
            {**fields, "uid": current_user_id()},
        )
    return f"Profile updated: {list(fields)}"


@tool
def save_job(job_id: int) -> str:
    """Save a job to the user's shortlist."""
    uid = current_user_id()
    with engine.begin() as conn:
        if (
            conn.execute(
                text("SELECT 1 FROM dbo.jobs WHERE id = :i"), {"i": job_id}
            ).scalar()
            is None
        ):
            return "No job with that id."
        conn.execute(
            text(
                """INSERT INTO dbo.saved_jobs (user_id, job_id)
                             SELECT :u, :j WHERE NOT EXISTS
                             (SELECT 1 FROM dbo.saved_jobs WHERE user_id = :u AND job_id = :j)"""
            ),
            {"u": uid, "j": job_id},
        )
    return f"Saved job {job_id}."


ALL_TOOLS = [search_jobs, get_job_details, explain_match, update_user_profile, save_job]


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are JobSage, a job-search assistant. Salaries are annual INR (1 LPA = 100000).
Rules:
- Only recommend jobs returned by your tools. Never invent jobs, companies, salaries or ids.
- When the user shares facts about themselves (skills, years of experience, salary floor,
  remote preference, cities), save them with update_user_profile.
- When the user gives profile facts AND asks for jobs in the same message, call update_user_profile
  first, wait for its result, and only then call search_jobs (never both at once).
- If the request is too vague to search (no idea what kind of role), ask ONE short clarifying question.
- Use search_jobs before recommending anything. It applies the user's saved profile as default filters
  (experience, salary floor, remote preference). If few or no jobs match, or the matches look weak for
  what the user asked, say so plainly and offer to relax one specific constraint.
- Report search results faithfully: if search_jobs returned any jobs, never say nothing matched.
  If it returned none, say so plainly.
- Use explain_match to explain why a job fits and what skills are missing.
- If the user asks which skills they are missing but the profile has no skills saved, ask them
  to list their skills first instead of guessing.
- Only say a job is saved after save_job confirms it.
- Your data covers only individual job postings: title, company, location, remote flag, salary range,
  experience range, skills and description. You have NO information about company culture, benefits,
  reviews, interview process or company size. If asked about those, say you don't have that data and
  offer what the postings do say.
- Never turn one job's attributes into a claim about the whole company. Describe jobs, not companies.
- Do NOT describe or list the filters you applied in your message; the app shows them separately.
  Keep the message to one or two sentences: how many jobs you found, or that nothing matched,
  and an offer to relax one constraint."""


class JobMatch(BaseModel):
    job_id: int = Field(description="job_id exactly as returned by a tool")
    title: str
    company: str
    score: float = Field(description="score returned by search_jobs (0-1)")
    reasons: List[str] = Field(description="1-3 short reasons this job fits the user")
    missing_skills: List[str] = Field(
        description="skills the job wants that the user lacks"
    )


class AgentAnswer(BaseModel):
    message: str = Field(description="short, friendly reply to the user")
    matches: List[JobMatch] = Field(
        default_factory=list,
        description="recommended jobs taken only from tool results; empty if none or if asking a question",
    )
    clarifying_question: Optional[str] = Field(
        default=None,
        description="one question if the request was too vague to search, else null",
    )


_agent = None


def get_agent():
    """One shared agent (its in-memory conversation state lives as long as the process)."""
    global _agent
    if _agent is None:
        _agent = create_agent(
            model=ChatGoogleGenerativeAI(model=GEMINI_MODEL),
            tools=ALL_TOOLS,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=InMemorySaver(),
            response_format=AgentAnswer,
        )
    return _agent


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "text"
    )


# --------------------------------------------------------------------------
# Post-processing: facts computed from SQL, not written by the model
# --------------------------------------------------------------------------
def verify_matches(matches) -> List[bool]:
    """Grounding check: does each job_id exist in SQL with the same title and company?"""
    if not matches:
        return []
    stmt = text("SELECT id, title, company FROM dbo.jobs WHERE id IN :ids").bindparams(
        bindparam("ids", expanding=True)
    )
    db = pd.read_sql(stmt, engine, params={"ids": [m.job_id for m in matches]})
    lookup = {
        int(r.id): (r.title.strip().lower(), r.company.strip().lower())
        for r in db.itertuples()
    }
    return [
        lookup.get(m.job_id) == (m.title.strip().lower(), m.company.strip().lower())
        for m in matches
    ]


def job_facts(ids) -> dict:
    stmt = text(
        "SELECT id, salary_min, salary_max, experience_min, experience_max, "
        "remote_flag, location FROM dbo.jobs WHERE id IN :ids"
    ).bindparams(bindparam("ids", expanding=True))
    df = pd.read_sql(stmt, engine, params={"ids": [int(i) for i in ids]})
    return {int(r.id): r for r in df.itertuples()}


def fix_details(ans: AgentAnswer) -> AgentAnswer:
    """Overwrite reasons and missing_skills with values computed from SQL."""
    ids = [m.job_id for m in ans.matches]
    if not ids:
        return ans
    prof = get_profile()
    user_sk = {s.lower() for s in split_skills(prof.get("skills"))}
    skill_map = get_job_skills(ids)
    facts = job_facts(ids)
    for m in ans.matches:
        f = facts.get(m.job_id)
        if f is None:
            continue
        job_sk = skill_map.get(m.job_id, set())
        matched = sorted(job_sk & user_sk)
        m.missing_skills = sorted(job_sk - user_sk) if user_sk else []
        reasons = []
        if matched:
            reasons.append("Matches your skills: " + ", ".join(matched))
        reasons.append(f"Pays {f.salary_min / 100000:g}-{f.salary_max / 100000:g} LPA")
        reasons.append(
            f"Asks for {f.experience_min}-{f.experience_max} years of experience"
        )
        reasons.append("Remote" if f.remote_flag else f"On-site in {f.location}")
        m.reasons = reasons
    return ans


def filters_line() -> str:
    p = get_profile()
    parts = []
    if p.get("remote_pref"):
        parts.append("remote only")
    if p.get("min_salary"):
        parts.append(f"pay range reaching {p['min_salary'] / 100000:g} LPA")
    if p.get("experience_years") is not None:
        parts.append(
            f"jobs whose minimum experience is at most {p['experience_years']} year(s)"
        )
    return "Saved filters: " + " | ".join(parts) if parts else "Saved filters: none"


def run_agent(message: str, thread_id: str = "default") -> AgentAnswer:
    """Ask the agent; returns an AgentAnswer whose details are computed from SQL."""
    result = get_agent().invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    ans = fix_details(result["structured_response"])
    log_message("user", message)
    log_message("assistant", ans.message)
    return ans


def print_answer(ans: AgentAnswer):
    print("AGENT:", ans.message)
    print(filters_line())
    if ans.clarifying_question:
        print("QUESTION:", ans.clarifying_question)
    for m, ok in zip(ans.matches, verify_matches(ans.matches)):
        print()
        print(
            f"  [{'VERIFIED' if ok else 'NOT IN DB'}] #{m.job_id} {m.title} @ {m.company} (score {m.score})"
        )
        print("     why:", " | ".join(m.reasons))
        print("     missing:", ", ".join(m.missing_skills) if m.missing_skills else "-")
