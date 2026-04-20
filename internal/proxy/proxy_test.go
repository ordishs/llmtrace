package proxy

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ordishs/llmtrace/internal/trace"
)

func newTestProxy(t *testing.T, handler http.HandlerFunc, sinkSize int) (*httptest.Server, *httptest.Server, chan *trace.Trace, *atomic.Uint64) {
	t.Helper()

	upstream := httptest.NewServer(handler)

	sink := make(chan *trace.Trace, sinkSize)

	var dropped atomic.Uint64

	u, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatalf("parse upstream: %v", err)
	}

	p, err := New(Config{
		Upstream: u,
		Sink:     sink,
		Dropped:  &dropped,
	})
	if err != nil {
		t.Fatalf("new proxy: %v", err)
	}

	proxySrv := httptest.NewServer(p)

	t.Cleanup(func() {
		proxySrv.Close()
		upstream.Close()
	})

	return proxySrv, upstream, sink, &dropped
}

func TestProxyForwardsAndTracesOpenAINonStreaming(t *testing.T) {
	upstreamBody := `{"id":"abc","model":"gpt-4o","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":13,"completion_tokens":4,"total_tokens":17}}`

	proxySrv, _, sink, _ := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("unexpected upstream path: %s", r.URL.Path)
		}

		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), `"model":"gpt-4o"`) {
			t.Errorf("request body not forwarded correctly: %s", body)
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		_, _ = io.WriteString(w, upstreamBody)
	}, 16)

	reqBody := `{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("post: %v", err)
	}

	got, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read body: %v", err)
	}

	if string(got) != upstreamBody {
		t.Errorf("body mismatch:\nwant: %s\ngot:  %s", upstreamBody, got)
	}

	tr := recvTrace(t, sink, 2*time.Second)

	if tr.Endpoint != "/v1/chat/completions" {
		t.Errorf("endpoint: got %q", tr.Endpoint)
	}

	if tr.Model != "gpt-4o" {
		t.Errorf("model: got %q", tr.Model)
	}

	if tr.StatusCode != 200 {
		t.Errorf("status: got %d", tr.StatusCode)
	}

	if tr.PromptTokens != 13 || tr.CompletionTokens != 4 || tr.TotalTokens != 17 {
		t.Errorf("tokens: got prompt=%d completion=%d total=%d", tr.PromptTokens, tr.CompletionTokens, tr.TotalTokens)
	}

	if tr.TTFTMs <= 0 {
		t.Errorf("ttft_ms: want >0, got %v", tr.TTFTMs)
	}

	if tr.ResponseBytes != int64(len(upstreamBody)) {
		t.Errorf("response_bytes: want %d, got %d", len(upstreamBody), tr.ResponseBytes)
	}

	if tr.StartTs == 0 || tr.EndTs == 0 {
		t.Error("start_ts/end_ts must be set")
	}
}

func TestProxyOpenAIStreamingIncludeUsage(t *testing.T) {
	chunks := []string{
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{"content":"hello"}}]}` + "\n\n",
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{"content":" world"}}]}` + "\n\n",
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{}}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}` + "\n\n",
		"data: [DONE]\n\n",
	}

	proxySrv, _, sink, _ := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(200)

		flusher, _ := w.(http.Flusher)

		for _, c := range chunks {
			_, _ = io.WriteString(w, c)
			if flusher != nil {
				flusher.Flush()
			}

			time.Sleep(5 * time.Millisecond)
		}
	}, 16)

	reqBody := `{"model":"gpt-4o","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("post: %v", err)
	}

	got, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read: %v", err)
	}

	want := strings.Join(chunks, "")
	if string(got) != want {
		t.Errorf("body mismatch")
	}

	tr := recvTrace(t, sink, 2*time.Second)

	if !tr.Streaming {
		t.Error("expected streaming=true")
	}

	if tr.PromptTokens != 5 || tr.CompletionTokens != 2 || tr.TotalTokens != 7 {
		t.Errorf("tokens: prompt=%d completion=%d total=%d", tr.PromptTokens, tr.CompletionTokens, tr.TotalTokens)
	}

	if tr.FirstTokenTs == 0 || tr.FirstTokenTs < tr.StartTs {
		t.Errorf("first_token_ts must be set and >= start_ts, got start=%v ftt=%v", tr.StartTs, tr.FirstTokenTs)
	}
}

func TestProxyAnthropicStreaming(t *testing.T) {
	stream := "" +
		"event: message_start\n" +
		`data: {"type":"message_start","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":42,"output_tokens":1}}}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","usage":{"output_tokens":17}}` + "\n\n"

	proxySrv, _, sink, _ := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		_, _ = io.WriteString(w, stream)
	}, 16)

	reqBody := `{"model":"claude-3-5-sonnet","stream":true,"messages":[{"role":"user","content":"hi"}]}`

	resp, err := http.Post(proxySrv.URL+"/v1/messages", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("post: %v", err)
	}

	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	tr := recvTrace(t, sink, 2*time.Second)

	if tr.Endpoint != "/v1/messages" {
		t.Errorf("endpoint: got %q", tr.Endpoint)
	}

	if tr.PromptTokens != 42 || tr.CompletionTokens != 17 {
		t.Errorf("tokens: prompt=%d completion=%d", tr.PromptTokens, tr.CompletionTokens)
	}
}

func TestProxyForwardsNonObservableEndpoint(t *testing.T) {
	// /v1/models shouldn't be token-parsed, but must be forwarded & traced
	// (endpoint, bytes, status).
	proxySrv, _, sink, _ := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		_, _ = io.WriteString(w, `{"data":[]}`)
	}, 16)

	resp, err := http.Get(proxySrv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("get: %v", err)
	}

	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	tr := recvTrace(t, sink, 2*time.Second)

	if tr.Endpoint != "/v1/models" {
		t.Errorf("endpoint: got %q", tr.Endpoint)
	}

	if tr.StatusCode != 200 {
		t.Errorf("status: got %d", tr.StatusCode)
	}

	if tr.PromptTokens != 0 || tr.CompletionTokens != 0 {
		t.Errorf("non-observable endpoint should have no token parsing, got prompt=%d completion=%d", tr.PromptTokens, tr.CompletionTokens)
	}

	if tr.ResponseBytes == 0 {
		t.Error("response_bytes must be recorded")
	}
}

func TestProxyFullSinkDropsCounterNotBlocked(t *testing.T) {
	// Fill the sink up front so the next request's trace is dropped.
	proxySrv, _, sink, dropped := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"model":"x","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}, 1)

	// Fill the sink (capacity 1).
	sink <- &trace.Trace{TraceID: "blocker"}

	reqBody := `{"model":"x","messages":[]}`

	done := make(chan struct{})
	go func() {
		defer close(done)
		resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		if err != nil {
			t.Errorf("post: %v", err)
			return
		}

		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}()

	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("request blocked despite full sink — non-blocking guarantee violated")
	}

	// Give the teeReader a beat to call Close (Post returns once the body is
	// drained; Close runs synchronously in our teeReader).
	deadline := time.Now().Add(1 * time.Second)
	for dropped.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}

	if dropped.Load() == 0 {
		t.Error("expected dropped counter to increment")
	}
}

func TestProxyByteForwardingIntegrity(t *testing.T) {
	// Send a sizeable binary-ish body (inside an SSE stream) and assert the
	// client receives it byte-for-byte.
	var up bytes.Buffer
	for i := 0; i < 500; i++ {
		fmt.Fprintf(&up, "data: {\"i\":%d,\"model\":\"m\"}\n\n", i)
	}

	want := up.String()

	proxySrv, _, _, _ := newTestProxy(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, want)
	}, 16)

	resp, err := http.Post(proxySrv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","stream":true}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}

	got, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	if string(got) != want {
		t.Errorf("byte forwarding mismatch: want %d bytes, got %d bytes", len(want), len(got))
	}
}

func recvTrace(t *testing.T, ch <-chan *trace.Trace, timeout time.Duration) *trace.Trace {
	t.Helper()

	select {
	case tr := <-ch:
		return tr
	case <-time.After(timeout):
		t.Fatal("timed out waiting for trace")
		return nil
	}
}
