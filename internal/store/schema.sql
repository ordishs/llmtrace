CREATE TABLE IF NOT EXISTS traces (
  id                INTEGER PRIMARY KEY,
  trace_id          TEXT NOT NULL UNIQUE,
  start_ts          REAL NOT NULL,
  first_token_ts    REAL,
  end_ts            REAL,
  endpoint          TEXT NOT NULL,
  model             TEXT,
  streaming         INTEGER NOT NULL,
  status_code       INTEGER,
  prompt_tokens     INTEGER,
  completion_tokens INTEGER,
  total_tokens      INTEGER,
  ttft_ms           REAL,
  gen_ms            REAL,
  tokens_per_sec    REAL,
  request_bytes     INTEGER,
  response_bytes    INTEGER,
  client_ua         TEXT,
  error             TEXT,
  prompt_sha256     TEXT,
  prompt_prefix     TEXT
);

CREATE INDEX IF NOT EXISTS traces_start_ts_idx ON traces(start_ts DESC);
CREATE INDEX IF NOT EXISTS traces_model_idx    ON traces(model);
