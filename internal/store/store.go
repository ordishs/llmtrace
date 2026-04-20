package store

import (
	"context"
	"database/sql"
	_ "embed"
	"fmt"
	"log/slog"
	"strings"
	"time"

	_ "modernc.org/sqlite"

	"github.com/ordishs/llmtrace/internal/trace"
)

//go:embed schema.sql
var schemaSQL string

const (
	batchSize     = 50
	flushInterval = 100 * time.Millisecond
)

type Store struct {
	db  *sql.DB
	in  chan *trace.Trace
	log *slog.Logger
}

func Open(path string, bufferSize int, log *slog.Logger) (*Store, error) {
	if log == nil {
		log = slog.Default()
	}

	dsn := fmt.Sprintf("file:%s?_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=busy_timeout(5000)", path)

	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}

	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)

	if _, err := db.Exec(schemaSQL); err != nil {
		db.Close()
		return nil, fmt.Errorf("apply schema: %w", err)
	}

	if bufferSize <= 0 {
		bufferSize = 4096
	}

	return &Store{
		db:  db,
		in:  make(chan *trace.Trace, bufferSize),
		log: log,
	}, nil
}

func (s *Store) Sink() chan<- *trace.Trace {
	return s.in
}

func (s *Store) DB() *sql.DB {
	return s.db
}

func (s *Store) Close() error {
	return s.db.Close()
}

func (s *Store) Run(ctx context.Context) {
	batch := make([]*trace.Trace, 0, batchSize)

	tick := time.NewTicker(flushInterval)
	defer tick.Stop()

	flush := func() {
		if len(batch) == 0 {
			return
		}

		if err := s.insertBatch(batch); err != nil {
			s.log.Error("trace batch insert failed", "err", err, "batch", len(batch))
		}

		batch = batch[:0]
	}

	for {
		select {
		case <-ctx.Done():
			// Drain any remaining traces already queued.
			for {
				select {
				case t := <-s.in:
					batch = append(batch, t)
					if len(batch) >= batchSize {
						flush()
					}
				default:
					flush()
					return
				}
			}
		case t := <-s.in:
			batch = append(batch, t)
			if len(batch) >= batchSize {
				flush()
			}
		case <-tick.C:
			flush()
		}
	}
}

func (s *Store) insertBatch(batch []*trace.Trace) error {
	if len(batch) == 0 {
		return nil
	}

	const cols = 20

	var b strings.Builder
	b.WriteString(`INSERT OR IGNORE INTO traces (
		trace_id, start_ts, first_token_ts, end_ts, endpoint, model, streaming,
		status_code, prompt_tokens, completion_tokens, total_tokens, ttft_ms,
		gen_ms, tokens_per_sec, request_bytes, response_bytes, client_ua, error,
		prompt_sha256, prompt_prefix
	) VALUES `)

	args := make([]any, 0, len(batch)*cols)
	for i, t := range batch {
		if i > 0 {
			b.WriteByte(',')
		}

		b.WriteString("(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")

		args = append(args,
			t.TraceID,
			t.StartTs,
			nullFloat(t.FirstTokenTs),
			nullFloat(t.EndTs),
			t.Endpoint,
			nullString(t.Model),
			boolInt(t.Streaming),
			nullInt(t.StatusCode),
			nullInt(t.PromptTokens),
			nullInt(t.CompletionTokens),
			nullInt(t.TotalTokens),
			nullFloat(t.TTFTMs),
			nullFloat(t.GenMs),
			nullFloat(t.TokensPerSec),
			t.RequestBytes,
			t.ResponseBytes,
			nullString(t.ClientUA),
			nullString(t.Error),
			nullString(t.PromptSHA256),
			nullString(t.PromptPrefix),
		)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin tx: %w", err)
	}

	if _, err := tx.ExecContext(ctx, b.String(), args...); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("exec insert: %w", err)
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit: %w", err)
	}

	return nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}

	return 0
}

func nullFloat(f float64) any {
	if f == 0 {
		return nil
	}

	return f
}

func nullInt(i int) any {
	if i == 0 {
		return nil
	}

	return i
}

func nullString(s string) any {
	if s == "" {
		return nil
	}

	return s
}
