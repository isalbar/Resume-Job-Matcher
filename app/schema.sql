CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT NOT NULL,              -- 'remotive' | 'seed'
    source_id       TEXT NOT NULL,
    title           TEXT NOT NULL,
    company         TEXT NOT NULL,
    location        TEXT,                       -- e.g. 'Worldwide', 'India', 'USA'
    is_remote       BOOLEAN NOT NULL DEFAULT TRUE,
    seniority       TEXT NOT NULL DEFAULT 'unknown', -- intern|junior|mid|senior|lead|unknown
    skills          TEXT[] NOT NULL DEFAULT '{}',    -- canonical skill names
    description     TEXT NOT NULL,              -- cleaned plain text
    url             TEXT,
    posted_at       TIMESTAMPTZ,
    content_hash    TEXT NOT NULL,              -- sha256 of title+company+description
    embedding       vector(384),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, source_id)
);

CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw
    ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS jobs_active_idx ON jobs (is_active);
CREATE INDEX IF NOT EXISTS jobs_seniority_idx ON jobs (seniority);
CREATE INDEX IF NOT EXISTS jobs_skills_gin ON jobs USING gin (skills);

CREATE TABLE IF NOT EXISTS resumes (
    id              BIGSERIAL PRIMARY KEY,
    content_hash    TEXT UNIQUE NOT NULL,
    raw_text        TEXT NOT NULL,
    profile         JSONB NOT NULL,             -- ResumeProfile
    embedding       vector(384),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS preferences (
    resume_id       BIGINT PRIMARY KEY REFERENCES resumes(id) ON DELETE CASCADE,
    remote_only     BOOLEAN NOT NULL DEFAULT FALSE,
    locations       TEXT[] NOT NULL DEFAULT '{}',
    never_keywords  TEXT[] NOT NULL DEFAULT '{}',  -- e.g. 'sales', 'unpaid'
    never_companies TEXT[] NOT NULL DEFAULT '{}',
    min_seniority   TEXT,
    max_seniority   TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    id              BIGSERIAL PRIMARY KEY,
    resume_id       BIGINT NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    signal          TEXT NOT NULL CHECK (signal IN ('up','down','never_company','never_job')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS explanations (
    resume_hash     TEXT NOT NULL,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    prompt_version  TEXT NOT NULL,
    explanation     JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (resume_hash, job_id, prompt_version)
);

CREATE TABLE IF NOT EXISTS evidence_maps (
    resume_hash     TEXT NOT NULL,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    prompt_version  TEXT NOT NULL,
    evidence        JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (resume_hash, job_id, prompt_version)
);

CREATE TABLE IF NOT EXISTS interview_sessions (
    id              BIGSERIAL PRIMARY KEY,
    resume_id       BIGINT NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    job_id          BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    questions       JSONB NOT NULL,
    answers         JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
