package proxy

import (
	"io"
	"sync/atomic"
	"time"

	"github.com/ordishs/llmtrace/internal/sse"
	"github.com/ordishs/llmtrace/internal/trace"
)

// teeReader wraps an upstream response body. It observes bytes on the way to
// the client, feeds them to the SSE parser, and on Close hands the trace to a
// non-blocking sink. All mutation of the trace happens from the single
// goroutine calling Read/Close (the request goroutine), so no locks are needed.
type teeReader struct {
	up     io.ReadCloser
	trace  *trace.Trace
	parser *sse.Parser
	sink   chan<- *trace.Trace

	dropped *atomic.Uint64

	resBytes int64
	closed   bool
}

func newTeeReader(up io.ReadCloser, t *trace.Trace, parser *sse.Parser, sink chan<- *trace.Trace, dropped *atomic.Uint64) *teeReader {
	return &teeReader{
		up:      up,
		trace:   t,
		parser:  parser,
		sink:    sink,
		dropped: dropped,
	}
}

func (t *teeReader) Read(p []byte) (int, error) {
	n, err := t.up.Read(p)
	if n > 0 {
		if t.trace.FirstTokenTs == 0 {
			t.trace.FirstTokenTs = nowSeconds()
		}

		t.parser.Feed(p[:n], t.trace)
		t.resBytes += int64(n)
	}

	return n, err
}

func (t *teeReader) Close() error {
	if t.closed {
		return t.up.Close()
	}

	t.closed = true

	t.trace.EndTs = nowSeconds()
	t.trace.ResponseBytes = t.resBytes
	t.parser.Close(t.trace)
	t.trace.Finalize()

	select {
	case t.sink <- t.trace:
	default:
		if t.dropped != nil {
			t.dropped.Add(1)
		}
	}

	return t.up.Close()
}

func nowSeconds() float64 {
	return float64(time.Now().UnixNano()) / 1e9
}
