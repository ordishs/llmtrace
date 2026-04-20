package store

import (
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ordishs/llmtrace/internal/trace"
)

func TestStoreOpenAndSchema(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "traces.db")

	s, err := Open(path, 64, slog.New(slog.NewTextHandler(os.Stderr, nil)))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer s.Close()

	rows, err := s.DB().Query(`SELECT name FROM sqlite_master WHERE type='table' AND name='traces'`)
	if err != nil {
		t.Fatalf("query: %v", err)
	}
	defer rows.Close()

	if !rows.Next() {
		t.Fatal("traces table was not created")
	}
}

func TestStoreBatchInsertAndQuery(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "traces.db")

	s, err := Open(path, 64, slog.New(slog.NewTextHandler(os.Stderr, nil)))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer s.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan struct{})
	go func() {
		s.Run(ctx)
		close(done)
	}()

	now := float64(time.Now().Unix())

	for i := 0; i < 10; i++ {
		tr := trace.New("/v1/chat/completions")
		tr.StartTs = now + float64(i)
		tr.FirstTokenTs = now + float64(i) + 0.05
		tr.EndTs = now + float64(i) + 1.0
		tr.Model = "test-model"
		tr.Streaming = true
		tr.StatusCode = 200
		tr.PromptTokens = 10 + i
		tr.CompletionTokens = 20 + i
		tr.RequestBytes = 512
		tr.ResponseBytes = 2048
		tr.Finalize()

		s.Sink() <- tr
	}

	// Wait for the ticker to flush (flushInterval is 100ms).
	deadline := time.Now().Add(2 * time.Second)
	for {
		var n int
		if err := s.DB().QueryRow(`SELECT COUNT(*) FROM traces`).Scan(&n); err != nil {
			t.Fatalf("count: %v", err)
		}

		if n == 10 {
			break
		}

		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for writes, got %d rows", n)
		}

		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	<-done

	// Sanity-check computed fields on a single row.
	row := s.DB().QueryRow(`SELECT model, streaming, prompt_tokens, completion_tokens, total_tokens, ttft_ms
	                       FROM traces ORDER BY start_ts ASC LIMIT 1`)

	var (
		model            string
		streaming        int
		promptTokens     int
		completionTokens int
		totalTokens      int
		ttftMs           float64
	)

	if err := row.Scan(&model, &streaming, &promptTokens, &completionTokens, &totalTokens, &ttftMs); err != nil {
		t.Fatalf("scan: %v", err)
	}

	if model != "test-model" {
		t.Errorf("model: want test-model, got %q", model)
	}

	if streaming != 1 {
		t.Errorf("streaming: want 1, got %d", streaming)
	}

	if totalTokens == 0 {
		t.Error("total_tokens should be derived from prompt+completion")
	}

	if ttftMs <= 0 {
		t.Errorf("ttft_ms: want >0, got %v", ttftMs)
	}
}

func TestStoreBatchBoundary(t *testing.T) {
	// Push batchSize+1 rows at once; the writer must flush at batch boundary
	// without dropping the tail.
	dir := t.TempDir()
	path := filepath.Join(dir, "traces.db")

	s, err := Open(path, 256, slog.New(slog.NewTextHandler(os.Stderr, nil)))
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer s.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan struct{})
	go func() {
		s.Run(ctx)
		close(done)
	}()

	const total = batchSize + 7

	now := float64(time.Now().Unix())

	for i := 0; i < total; i++ {
		tr := trace.New("/v1/messages")
		tr.StartTs = now + float64(i)*0.01
		tr.EndTs = tr.StartTs + 0.5
		tr.StatusCode = 200
		tr.Streaming = false
		s.Sink() <- tr
	}

	deadline := time.Now().Add(3 * time.Second)
	for {
		var n int
		if err := s.DB().QueryRow(`SELECT COUNT(*) FROM traces`).Scan(&n); err != nil {
			t.Fatalf("count: %v", err)
		}

		if n == total {
			break
		}

		if time.Now().After(deadline) {
			t.Fatalf("timed out; have %d of %d", n, total)
		}

		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	<-done
}
