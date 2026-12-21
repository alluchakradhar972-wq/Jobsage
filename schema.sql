-- JobSage schema (T-SQL, SQL Server 2022). Safe to re-run: every object is created only if missing.
-- Create the database first:  IF DB_ID('JobSage') IS NULL CREATE DATABASE JobSage;
USE JobSage;

IF OBJECT_ID('dbo.jobs', 'U') IS NULL
CREATE TABLE dbo.jobs (
    id              INT IDENTITY(1,1) PRIMARY KEY,
    title           NVARCHAR(200)  NOT NULL,
    company         NVARCHAR(200)  NOT NULL,
    location        NVARCHAR(100)  NOT NULL,
    remote_flag     BIT            NOT NULL DEFAULT 0,
    salary_min      INT            NULL,
    salary_max      INT            NULL,
    experience_min  INT            NOT NULL DEFAULT 0,
    experience_max  INT            NULL,
    description     NVARCHAR(MAX)  NOT NULL,
    posted_at       DATE           NOT NULL DEFAULT CAST(GETDATE() AS DATE),
    content_hash    CHAR(64)       NULL,      -- used to re-embed only new or changed jobs
    is_active       BIT            NOT NULL DEFAULT 1
);

IF OBJECT_ID('dbo.skills', 'U') IS NULL
CREATE TABLE dbo.skills (
    id    INT IDENTITY(1,1) PRIMARY KEY,
    name  NVARCHAR(100) NOT NULL UNIQUE
);

IF OBJECT_ID('dbo.job_skills', 'U') IS NULL
CREATE TABLE dbo.job_skills (
    job_id    INT NOT NULL REFERENCES dbo.jobs(id),
    skill_id  INT NOT NULL REFERENCES dbo.skills(id),
    PRIMARY KEY (job_id, skill_id)
);

IF OBJECT_ID('dbo.user_profiles', 'U') IS NULL
CREATE TABLE dbo.user_profiles (
    id                   INT IDENTITY(1,1) PRIMARY KEY,
    name                 NVARCHAR(100) NOT NULL,
    skills               NVARCHAR(MAX) NULL,
    experience_years     INT           NULL,
    preferred_locations  NVARCHAR(300) NULL,
    min_salary           INT           NULL,
    remote_pref          BIT           NULL,
    summary              NVARCHAR(MAX) NULL,
    updated_at           DATETIME2     NOT NULL DEFAULT SYSUTCDATETIME()
);

IF OBJECT_ID('dbo.saved_jobs', 'U') IS NULL
CREATE TABLE dbo.saved_jobs (
    user_id   INT NOT NULL REFERENCES dbo.user_profiles(id),
    job_id    INT NOT NULL REFERENCES dbo.jobs(id),
    saved_at  DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    PRIMARY KEY (user_id, job_id)
);

IF OBJECT_ID('dbo.chat_messages', 'U') IS NULL
CREATE TABLE dbo.chat_messages (
    id          INT IDENTITY(1,1) PRIMARY KEY,
    user_id     INT           NOT NULL REFERENCES dbo.user_profiles(id),
    role        VARCHAR(20)   NOT NULL,
    content     NVARCHAR(MAX) NOT NULL,
    created_at  DATETIME2     NOT NULL DEFAULT SYSUTCDATETIME()
);

IF OBJECT_ID('dbo.eval_cases', 'U') IS NULL
CREATE TABLE dbo.eval_cases (
    id                INT IDENTITY(1,1) PRIMARY KEY,
    query             NVARCHAR(500) NOT NULL,
    expected_job_ids  NVARCHAR(500) NOT NULL,   -- JSON list of job ids
    notes             NVARCHAR(500) NULL        -- JSON: keywords and filters used to build the ground truth
);

-- Indexes on the columns the search filters use
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_jobs_filter')
CREATE INDEX ix_jobs_filter ON dbo.jobs (is_active, location, remote_flag, experience_min);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_job_skills_skill')
CREATE INDEX ix_job_skills_skill ON dbo.job_skills (skill_id);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'ix_chat_user')
CREATE INDEX ix_chat_user ON dbo.chat_messages (user_id, created_at);
