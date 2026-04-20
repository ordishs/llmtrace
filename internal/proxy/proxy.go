// Package proxy implements the streaming reverse proxy that observes
// per-request telemetry without interfering with the response path.
package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/ordishs/llmtrace/internal/sse"
	"github.com/ordishs/llmtrace/internal/trace"
)

// requestBodyLimit caps how much of the request body we read for shallow
// parsing of {model, streaming}. Bodies above this still forward unchanged.
const requestBodyLimit = 1 << 20 // 1 MiB

// Config configures the proxy.
type Config struct {
	Upstream *url.URL
	Sink     chan<- *trace.Trace
	Dropped  *atomic.Uint64
}

// Proxy is an http.Handler that forwards requests to an upstream inference
// server while recording a Trace per request.
type Proxy struct {
	cfg      Config
	reverse  *httputil.ReverseProxy
	upstream *url.URL
}

// New builds a Proxy. The caller owns the sink channel and dropped counter.
func New(cfg Config) (*Proxy, error) {
	if cfg.Upstream == nil {
		return nil, errors.New("proxy: upstream is required")
	}

	if cfg.Sink == nil {
		return nil, errors.New("proxy: sink channel is required")
	}

	if cfg.Dropped == nil {
		cfg.Dropped = &atomic.Uint64{}
	}

	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		MaxIdleConns:          512,
		MaxIdleConnsPerHost:   256,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ForceAttemptHTTP2:     true,
	}

	p := &Proxy{
		cfg:      cfg,
		upstream: cfg.Upstream,
	}

	rp := &httputil.ReverseProxy{
		Transport:     transport,
		Director:      p.director,
		FlushInterval: -1, // stream as soon as bytes arrive (critical for SSE)
	}

	rp.ModifyResponse = p.modifyResponse
	rp.ErrorHandler = p.errorHandler

	p.reverse = rp

	return p, nil
}

// ServeHTTP implements http.Handler.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	endpoint := r.URL.Path

	t := trace.New(endpoint)
	t.StartTs = nowSeconds()
	t.ClientUA = r.Header.Get("User-Agent")
	t.RequestBytes = r.ContentLength

	flavor, observable := classify(endpoint)

	streaming, rawBody := p.sniffRequest(r, t, observable)
	t.Streaming = streaming

	if observable && len(rawBody) > 0 {
		t.PromptSHA256 = trace.HashPrompt(rawBody)
	}

	parser := sse.NewParser(flavor, streaming)

	ctx := context.WithValue(r.Context(), stateKey{}, &reqState{
		trace:  t,
		parser: parser,
		flavor: flavor,
	})

	p.reverse.ServeHTTP(w, r.WithContext(ctx))
}

func (p *Proxy) director(r *http.Request) {
	r.URL.Scheme = p.upstream.Scheme
	r.URL.Host = p.upstream.Host

	if p.upstream.Path != "" && p.upstream.Path != "/" {
		r.URL.Path = strings.TrimRight(p.upstream.Path, "/") + r.URL.Path
	}

	r.Host = p.upstream.Host
}

func (p *Proxy) modifyResponse(resp *http.Response) error {
	st := stateFrom(resp.Request.Context())
	if st == nil {
		return nil
	}

	st.trace.StatusCode = resp.StatusCode

	// If the upstream returns text/event-stream but the request didn't say
	// stream:true (or we couldn't tell), refine the parser.
	ct := resp.Header.Get("Content-Type")
	if strings.Contains(ct, "text/event-stream") && !st.trace.Streaming {
		st.trace.Streaming = true
		st.parser = sse.NewParser(st.flavor, true)
	}

	resp.Body = newTeeReader(resp.Body, st.trace, st.parser, p.cfg.Sink, p.cfg.Dropped)

	return nil
}

func (p *Proxy) errorHandler(w http.ResponseWriter, r *http.Request, err error) {
	st := stateFrom(r.Context())
	if st != nil {
		st.trace.Error = err.Error()
		st.trace.EndTs = nowSeconds()
		st.trace.StatusCode = http.StatusBadGateway
		st.trace.Finalize()

		select {
		case p.cfg.Sink <- st.trace:
		default:
			if p.cfg.Dropped != nil {
				p.cfg.Dropped.Add(1)
			}
		}
	}

	http.Error(w, fmt.Sprintf("upstream error: %v", err), http.StatusBadGateway)
}

// sniffRequest peeks at the request body to extract {model, stream}. The body
// is fully restored before the reverse proxy forwards it.
func (p *Proxy) sniffRequest(r *http.Request, t *trace.Trace, observable bool) (streaming bool, raw []byte) {
	if r.Body == nil || r.ContentLength == 0 {
		return false, nil
	}

	if !observable {
		return false, nil
	}

	ct := r.Header.Get("Content-Type")
	if !strings.Contains(ct, "application/json") {
		return false, nil
	}

	limit := int64(requestBodyLimit)
	if r.ContentLength > 0 && r.ContentLength < limit {
		limit = r.ContentLength
	}

	buf := bytes.NewBuffer(make([]byte, 0, limit))

	_, err := io.CopyN(buf, r.Body, limit+1)
	if err != nil && !errors.Is(err, io.EOF) {
		r.Body = io.NopCloser(io.MultiReader(bytes.NewReader(buf.Bytes()), r.Body))
		return false, nil
	}

	body := buf.Bytes()

	if int64(len(body)) > requestBodyLimit {
		r.Body = io.NopCloser(bytes.NewReader(body))
		return false, nil
	}

	r.Body = io.NopCloser(bytes.NewReader(body))

	var probe struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}

	_ = json.Unmarshal(body, &probe)

	if probe.Model != "" {
		t.Model = probe.Model
	}

	return probe.Stream, body
}

func classify(endpoint string) (sse.Flavor, bool) {
	switch endpoint {
	case "/v1/chat/completions", "/v1/completions":
		return sse.FlavorOpenAI, true
	case "/v1/messages":
		return sse.FlavorAnthropic, true
	}

	return sse.FlavorRaw, false
}

type stateKey struct{}

type reqState struct {
	trace  *trace.Trace
	parser *sse.Parser
	flavor sse.Flavor
}

func stateFrom(ctx context.Context) *reqState {
	v, _ := ctx.Value(stateKey{}).(*reqState)
	return v
}
