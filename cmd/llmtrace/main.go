package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"
	_ "modernc.org/sqlite"

	"github.com/ordishs/llmtrace/internal/proxy"
	"github.com/ordishs/llmtrace/internal/store"
)

func main() {
	if err := newRootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func newRootCmd() *cobra.Command {
	root := &cobra.Command{
		Use:           "llmtrace",
		Short:         "Per-inference telemetry proxy for local LLM inference servers",
		SilenceUsage:  true,
		SilenceErrors: true,
	}

	root.AddCommand(newServeCmd(), newTailCmd(), newTopCmd(), newQueryCmd())
	return root
}

func newServeCmd() *cobra.Command {
	var (
		port       int
		upstream   string
		dbPath     string
		bufferSize int
	)

	cmd := &cobra.Command{
		Use:   "serve",
		Short: "Run the telemetry proxy in front of oMLX",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runServe(cmd.Context(), serveOpts{
				Port:       port,
				Upstream:   upstream,
				DBPath:     dbPath,
				BufferSize: bufferSize,
			})
		},
	}

	cmd.Flags().IntVar(&port, "port", 8080, "port to listen on")
	cmd.Flags().StringVar(&upstream, "upstream", "http://localhost:8000", "upstream inference server")
	cmd.Flags().StringVar(&dbPath, "db", "./traces.db", "SQLite database path")
	cmd.Flags().IntVar(&bufferSize, "buffer", 4096, "trace channel buffer size")

	return cmd
}

type serveOpts struct {
	Port       int
	Upstream   string
	DBPath     string
	BufferSize int
}

func runServe(parent context.Context, o serveOpts) error {
	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo}))

	upstreamURL, err := url.Parse(o.Upstream)
	if err != nil {
		return fmt.Errorf("parse upstream: %w", err)
	}

	if upstreamURL.Scheme == "" || upstreamURL.Host == "" {
		return fmt.Errorf("upstream must include scheme and host, got %q", o.Upstream)
	}

	s, err := store.Open(o.DBPath, o.BufferSize, log)
	if err != nil {
		return fmt.Errorf("open store: %w", err)
	}
	defer s.Close()

	var dropped atomic.Uint64

	px, err := proxy.New(proxy.Config{
		Upstream: upstreamURL,
		Sink:     s.Sink(),
		Dropped:  &dropped,
	})
	if err != nil {
		return fmt.Errorf("build proxy: %w", err)
	}

	ctx, cancel := signal.NotifyContext(parent, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	writerDone := make(chan struct{})
	go func() {
		s.Run(ctx)
		close(writerDone)
	}()

	mux := http.NewServeMux()
	mux.HandleFunc("/debug/stats", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"dropped":  dropped.Load(),
			"upstream": upstreamURL.String(),
			"db":       o.DBPath,
		})
	})
	mux.Handle("/", px)

	srv := &http.Server{
		Addr:              fmt.Sprintf(":%d", o.Port),
		Handler:           mux,
		ReadHeaderTimeout: 15 * time.Second,
	}

	serveErr := make(chan error, 1)
	go func() {
		log.Info("llmtrace listening", "addr", srv.Addr, "upstream", upstreamURL.String(), "db", o.DBPath)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			serveErr <- err
		}
		close(serveErr)
	}()

	select {
	case <-ctx.Done():
	case err := <-serveErr:
		if err != nil {
			return err
		}
	}

	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer shutdownCancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Warn("http shutdown", "err", err)
	}

	// ctx is already cancelled (or will be shortly); the writer will drain.
	<-writerDone

	return nil
}

func newTailCmd() *cobra.Command {
	var (
		dbPath   string
		interval time.Duration
	)

	cmd := &cobra.Command{
		Use:   "tail",
		Short: "Follow new trace rows as they are written",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runTail(cmd.Context(), dbPath, interval)
		},
	}

	cmd.Flags().StringVar(&dbPath, "db", "./traces.db", "SQLite database path")
	cmd.Flags().DurationVar(&interval, "interval", 1*time.Second, "poll interval")

	return cmd
}

func runTail(parent context.Context, dbPath string, interval time.Duration) error {
	db, err := openReadOnly(dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	ctx, cancel := signal.NotifyContext(parent, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	var lastID int64

	// Print any existing rows' last ID so we only show new ones.
	if err := db.QueryRowContext(ctx, `SELECT COALESCE(MAX(id), 0) FROM traces`).Scan(&lastID); err != nil {
		return fmt.Errorf("read max id: %w", err)
	}

	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "time\tendpoint\tmodel\tstatus\tttft_ms\tgen_ms\ttok/s\tprompt\tcompletion\ttrace_id")
	_ = w.Flush()

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			rows, err := db.QueryContext(ctx, `
				SELECT id, trace_id, start_ts, endpoint, model, status_code,
				       ttft_ms, gen_ms, tokens_per_sec,
				       prompt_tokens, completion_tokens
				FROM traces
				WHERE id > ?
				ORDER BY id ASC
				LIMIT 500`, lastID)
			if err != nil {
				return fmt.Errorf("query: %w", err)
			}

			for rows.Next() {
				var (
					id               int64
					traceID          string
					startTs          float64
					endpoint         string
					model            sql.NullString
					status           sql.NullInt64
					ttft             sql.NullFloat64
					genMs            sql.NullFloat64
					tps              sql.NullFloat64
					promptTokens     sql.NullInt64
					completionTokens sql.NullInt64
				)

				if err := rows.Scan(&id, &traceID, &startTs, &endpoint, &model, &status, &ttft, &genMs, &tps, &promptTokens, &completionTokens); err != nil {
					rows.Close()
					return fmt.Errorf("scan: %w", err)
				}

				fmt.Fprintf(w, "%s\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\n",
					time.Unix(int64(startTs), 0).Format("15:04:05"),
					endpoint,
					nsString(model),
					status.Int64,
					fmtFloat(ttft, 1),
					fmtFloat(genMs, 1),
					fmtFloat(tps, 2),
					fmtInt(promptTokens),
					fmtInt(completionTokens),
					traceID,
				)

				lastID = id
			}

			rows.Close()
			_ = w.Flush()
		}
	}
}

func newTopCmd() *cobra.Command {
	var (
		dbPath   string
		window   time.Duration
		interval time.Duration
	)

	cmd := &cobra.Command{
		Use:   "top",
		Short: "Aggregate stats over a trailing window",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runTop(cmd.Context(), dbPath, window, interval)
		},
	}

	cmd.Flags().StringVar(&dbPath, "db", "./traces.db", "SQLite database path")
	cmd.Flags().DurationVar(&window, "window", 60*time.Second, "trailing aggregation window")
	cmd.Flags().DurationVar(&interval, "interval", 1*time.Second, "refresh interval")

	return cmd
}

func runTop(parent context.Context, dbPath string, window, interval time.Duration) error {
	db, err := openReadOnly(dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	ctx, cancel := signal.NotifyContext(parent, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	render := func() error {
		cutoff := float64(time.Now().Add(-window).Unix())

		rows, err := db.QueryContext(ctx, `
			SELECT
			  COALESCE(model, '<unknown>') AS model,
			  COUNT(*) AS n,
			  AVG(ttft_ms) AS ttft_avg,
			  AVG(tokens_per_sec) AS tps_avg,
			  SUM(prompt_tokens) AS p_tokens,
			  SUM(completion_tokens) AS c_tokens
			FROM traces
			WHERE start_ts >= ?
			GROUP BY model
			ORDER BY n DESC`, cutoff)
		if err != nil {
			return fmt.Errorf("query: %w", err)
		}
		defer rows.Close()

		fmt.Print("\033[H\033[2J") // clear screen
		fmt.Printf("llmtrace top — window=%s  refreshed=%s\n\n", window, time.Now().Format("15:04:05"))

		w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
		fmt.Fprintln(w, "model\trequests\tavg_ttft_ms\tavg_tok/s\tprompt_tok\tcompletion_tok")

		for rows.Next() {
			var (
				model string
				n     int64
				ttft  sql.NullFloat64
				tps   sql.NullFloat64
				pTok  sql.NullInt64
				cTok  sql.NullInt64
			)

			if err := rows.Scan(&model, &n, &ttft, &tps, &pTok, &cTok); err != nil {
				return fmt.Errorf("scan: %w", err)
			}

			fmt.Fprintf(w, "%s\t%d\t%s\t%s\t%s\t%s\n",
				model,
				n,
				fmtFloat(ttft, 1),
				fmtFloat(tps, 2),
				fmtInt(pTok),
				fmtInt(cTok),
			)
		}

		return w.Flush()
	}

	if err := render(); err != nil {
		return err
	}

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			if err := render(); err != nil {
				return err
			}
		}
	}
}

func newQueryCmd() *cobra.Command {
	var (
		dbPath  string
		jsonOut bool
		limit   int
	)

	cmd := &cobra.Command{
		Use:   "query [where-clause]",
		Short: "Ad-hoc query against the traces table",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			where := ""
			if len(args) == 1 {
				where = args[0]
			}

			return runQuery(cmd.Context(), dbPath, where, limit, jsonOut)
		},
	}

	cmd.Flags().StringVar(&dbPath, "db", "./traces.db", "SQLite database path")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "emit JSON instead of table")
	cmd.Flags().IntVar(&limit, "limit", 100, "max rows")

	return cmd
}

func runQuery(ctx context.Context, dbPath, where string, limit int, jsonOut bool) error {
	db, err := openReadOnly(dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	q := `SELECT trace_id, start_ts, endpoint, model, streaming, status_code,
	             ttft_ms, gen_ms, tokens_per_sec, prompt_tokens, completion_tokens,
	             total_tokens, request_bytes, response_bytes
	      FROM traces`

	if strings.TrimSpace(where) != "" {
		q += " WHERE " + where
	}

	q += fmt.Sprintf(" ORDER BY start_ts DESC LIMIT %d", limit)

	rows, err := db.QueryContext(ctx, q)
	if err != nil {
		return fmt.Errorf("query: %w", err)
	}
	defer rows.Close()

	cols, err := rows.Columns()
	if err != nil {
		return err
	}

	if jsonOut {
		enc := json.NewEncoder(os.Stdout)

		for rows.Next() {
			vals := make([]any, len(cols))
			ptrs := make([]any, len(cols))
			for i := range vals {
				ptrs[i] = &vals[i]
			}

			if err := rows.Scan(ptrs...); err != nil {
				return err
			}

			m := make(map[string]any, len(cols))
			for i, c := range cols {
				m[c] = vals[i]
			}

			if err := enc.Encode(m); err != nil {
				return err
			}
		}

		return rows.Err()
	}

	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, strings.Join(cols, "\t"))

	for rows.Next() {
		vals := make([]any, len(cols))
		ptrs := make([]any, len(cols))
		for i := range vals {
			ptrs[i] = &vals[i]
		}

		if err := rows.Scan(ptrs...); err != nil {
			return err
		}

		strs := make([]string, len(cols))
		for i, v := range vals {
			strs[i] = fmtAny(v)
		}

		fmt.Fprintln(w, strings.Join(strs, "\t"))
	}

	if err := rows.Err(); err != nil {
		return err
	}

	return w.Flush()
}

func openReadOnly(path string) (*sql.DB, error) {
	dsn := fmt.Sprintf("file:%s?mode=ro&_pragma=busy_timeout(5000)", path)

	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open db: %w", err)
	}

	if err := db.Ping(); err != nil {
		db.Close()
		return nil, fmt.Errorf("ping db: %w", err)
	}

	return db, nil
}

func nsString(n sql.NullString) string {
	if !n.Valid {
		return "-"
	}
	return n.String
}

func fmtFloat(n sql.NullFloat64, prec int) string {
	if !n.Valid {
		return "-"
	}
	return fmt.Sprintf("%.*f", prec, n.Float64)
}

func fmtInt(n sql.NullInt64) string {
	if !n.Valid {
		return "-"
	}
	return fmt.Sprintf("%d", n.Int64)
}

func fmtAny(v any) string {
	if v == nil {
		return "-"
	}

	switch x := v.(type) {
	case []byte:
		return string(x)
	case string:
		return x
	case float64:
		return fmt.Sprintf("%g", x)
	case int64:
		return fmt.Sprintf("%d", x)
	case bool:
		if x {
			return "true"
		}
		return "false"
	case time.Time:
		return x.Format(time.RFC3339)
	default:
		return fmt.Sprintf("%v", x)
	}
}
