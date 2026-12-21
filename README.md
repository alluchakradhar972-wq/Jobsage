# JobSage

A conversational job-matching agent. You tell it about yourself in plain language ("1 year of experience, I know SQL and Excel, I want a remote job paying at least 12 LPA") and it finds matching jobs, explains why each one fits, shows the skills you are missing and keeps a shortlist.

It combines **hard filters in T-SQL** with **semantic search over embeddings**, wraps them as tools for an LLM agent, and checks every recommendation against the database before showing it.

## What it does

- **Chat** with an agent that uses tools, remembers the conversation and saves your profile (skills, years of experience, salary floor, remote preference).
- **Hybrid search**: SQL filters first (location, remote, salary, experience, skills), then semantic ranking inside the matching jobs, then a rerank that also considers skill overlap and recency.
- **Structured answers**: the agent returns typed `AgentAnswer` / `JobMatch` objects, not free text.
- **Grounding check**: every recommended job is verified against SQL (same id, title and company). The "why this fits" reasons and the "skills you could add" lists are computed from SQL, not written by the model.
- **Changing index**: each job has a content hash, so only new or changed jobs are re-embedded and removed jobs are dropped from the vector index.
- **Evals** in the notebook and in an Evals tab: retrieval metrics and an LLM-as-judge groundedness check.

## Architecture
![alt text](image-1.png)


How one search works:

1. The agent saves any profile facts the user mentioned, then calls `search_jobs`.
2. Filters the model did not pass (experience, salary floor, remote) fall back to the saved profile.
3. `filter_jobs_sql` builds a parameterised T-SQL query and returns the candidate jobs.
4. Vector search runs **only inside those candidates**.
5. Semantic scores are normalised within the candidate pool, then reranked: `0.7 * semantic + 0.25 * skill_overlap + 0.05 * recency`.
6. The agent answers with a structured object. Code then overwrites the reasons and missing skills with values computed from SQL and verifies each job against the database.

## Data model

SQL Server, schema in [`schema.sql`](schema.sql):

| Table | Purpose |
|---|---|
| `jobs` | postings, with `content_hash` and `is_active` for index syncing |
| `skills`, `job_skills` | normalised skills and the job-to-skill link |
| `user_profiles` | saved skills, experience, salary floor, remote preference |
| `saved_jobs` | the user's shortlist |
| `chat_messages` | logged conversation turns |
| `eval_cases` | evaluation queries with expected job ids |

Indexes cover the columns used by the filters. The job postings are synthetic (generated with Gemini, about 400 jobs across ten role families), so no real company data is involved.

## Results

Measured on 20 evaluation queries over the 400-job dataset. "Expected" jobs for each query are the jobs that pass its filters and whose title contains role keywords.

| System | recall@5 | MRR | filters respected |
|---|---|---|---|
| Hybrid (SQL filters + semantic + rerank) | 0.805 | 0.950 | 1.00 |
| Semantic-only | 0.475 | 0.792 | 0.56 |

Raw numbers are in `eval_results.csv`.

**A ranking bug found by evaluation.** On the first 200-job dataset, the first version of hybrid search had *lower* recall than semantic-only (0.49 vs 0.54). Raw semantic scores sit in a narrow band, so the recency term (weighted 0.1) was outweighing relevance. Normalising semantic scores within each candidate pool lifted hybrid recall to 0.81 and MRR from 0.87 to 0.97.

**Answer groundedness.** An LLM judge scored 8 test prompts for whether every claim in the answer is supported by the tool results, and the SQL check verified every recommended job:

- Mean groundedness 4.88 / 5, with 100% of recommended jobs found in SQL.
- The first, lenient judge gave all 5s. A manual read showed it accepted an invented claim ("remote-first, collaborative company" inferred from one job posting). The judge was validated with a deliberately fabricated answer, tightened, and the agent's prompt was fixed so it says it has no data on company culture or benefits.

Per-prompt results are in `judge_results_v2.csv`.

## Limitations

- **Synthetic data.** The jobs are LLM-generated, so results say little about real-world search quality.
- **Proxy ground truth.** Expected jobs come from title keywords plus filters, so a relevant job with an unusual title counts as a miss and absolute recall is understated.
- **Tuned on the test queries.** The ranking weights were chosen by looking at the same 20 queries, so the numbers are somewhat optimistic for new queries. Some queries have very few expected jobs (for example 2), so single misses swing their scores.
- **Filter compliance is by design.** Hybrid applies the SQL filters first, so 100% filter compliance is guaranteed; recall and MRR are the fairer comparison.
- **Small groundedness test.** 8 prompts show the agent is not inventing job ids, not that it never will. The judge is the same model family as the agent. The judge run was done before the final prompt tweaks (the code-built "saved filters" line), so numbers may differ slightly if re-run.
- **Filter semantics.** "At least 12 LPA" means the job's pay range *reaches* 12, so an 8-12 LPA job passes. The experience filter checks the job's *minimum* requirement, so a job asking for 1-4 years passes for someone with 1 year.
- **Skill matching is exact text.** "advanced excel" does not match "excel".
- **Single demo user, no auth.** The profile and saved jobs persist in SQL, but the conversation memory is in-process and is lost when the app restarts.
- **Free-tier API limits.** Embedding is rate limited (about 100 requests per minute), so the first index build takes a few minutes.

## Setup

Prerequisites: Docker Desktop, [ODBC Driver 18 for SQL Server](https://learn.microsoft.com/sql/connect/odbc/download-odbc-driver-for-sql-server), Python 3.11+ and a Google AI Studio API key.

```bash
# 1. Install dependencies (a conda environment or venv is recommended)
pip install -r requirements.txt

# 2. Configure secrets
cp .env.example .env        # then edit .env: GOOGLE_API_KEY and DB_PASSWORD

# 3. Start SQL Server
docker compose up -d        # wait about 30 seconds for it to finish starting
```

4. Open `jobsage.ipynb` and run the cells in order. They create the `JobSage` database and the tables from `schema.sql`, generate and load the synthetic jobs, and build the vector index (a few minutes because of embedding rate limits).
5. Start the app:

```bash
streamlit run app.py
```

Note: SQLAlchemy is pinned below 2.1 because the 2.1 compiled extensions were blocked by Windows Application Control on the development machine. It is harmless elsewhere.

## Project structure

| File | What it is |
|---|---|
| `jobsage.ipynb` | the build walkthrough: database, data, indexing, retrieval, agent, evals |
| `jobsage_core.py` | final reusable code: database helpers, retrieval, tools, agent |
| `app.py` | Streamlit app |
| `schema.sql` | T-SQL schema and indexes |
| `docker-compose.yml` | SQL Server container |
| `eval_results.csv`, `judge_results_v2.csv` | measured results shown in the Evals tab |

## What I would do next

- Label a small relevance set by hand and use it for evaluation instead of title keywords.
- Add a cross-encoder or LLM reranker on the top results and measure it against the current rerank.
- Match skills semantically (embed skills) so "advanced excel" counts as "excel".
- Store conversation memory in SQL so it survives restarts, and add real user accounts.
- Log which recommendations users save or dismiss and use that as a feedback signal.
- Package the app in a Dockerfile and run the index sync on a schedule.
