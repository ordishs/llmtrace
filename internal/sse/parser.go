// Package sse parses streaming SSE frames (and full-body JSON responses)
// produced by OpenAI- and Anthropic-shaped inference endpoints. It is designed
// to run inline on the hot path: no allocations in the steady state beyond the
// line buffer, no locks, no goroutines.
package sse

import (
	"bytes"

	"github.com/ordishs/llmtrace/internal/trace"
)

// Flavor selects the response decoder.
type Flavor int

const (
	FlavorOpenAI Flavor = iota
	FlavorAnthropic
	// FlavorRaw: forward-only, no body parsing.
	FlavorRaw
)

// maxBodyBuffer caps how much non-streaming body we retain for final parsing.
// Streaming bodies are processed line-at-a-time and never filled into this
// buffer, so the cap only bites for very large single-shot responses.
const maxBodyBuffer = 2 * 1024 * 1024

type Parser struct {
	flavor    Flavor
	streaming bool

	// line buffer for streaming parsing
	line []byte

	// current SSE event name (resets each blank line)
	event []byte

	// full-body buffer for non-streaming parsing
	body       []byte
	bodyFilled bool
}

func NewParser(flavor Flavor, streaming bool) *Parser {
	return &Parser{
		flavor:    flavor,
		streaming: streaming,
		line:      make([]byte, 0, 256),
	}
}

// Feed incrementally processes a chunk of the upstream response body. It must
// not block and must not panic on malformed input.
func (p *Parser) Feed(chunk []byte, t *trace.Trace) {
	if p.flavor == FlavorRaw {
		return
	}

	if !p.streaming {
		// Accumulate up to the cap; parse at Close.
		room := maxBodyBuffer - len(p.body)
		if room <= 0 {
			p.bodyFilled = true
			return
		}

		if len(chunk) > room {
			p.body = append(p.body, chunk[:room]...)
			p.bodyFilled = true
		} else {
			p.body = append(p.body, chunk...)
		}

		return
	}

	// Streaming: split on '\n', dispatch complete lines.
	for len(chunk) > 0 {
		idx := bytes.IndexByte(chunk, '\n')
		if idx < 0 {
			p.line = append(p.line, chunk...)
			return
		}

		p.line = append(p.line, chunk[:idx]...)
		chunk = chunk[idx+1:]

		p.handleLine(t)
		p.line = p.line[:0]
	}
}

// Close notifies the parser that the body is complete. For non-streaming
// responses this is where the single JSON parse happens.
func (p *Parser) Close(t *trace.Trace) {
	if p.flavor == FlavorRaw {
		return
	}

	if p.streaming {
		// Flush any trailing line without a terminator.
		if len(p.line) > 0 {
			p.handleLine(t)
			p.line = p.line[:0]
		}

		return
	}

	if len(p.body) == 0 {
		return
	}

	switch p.flavor {
	case FlavorOpenAI:
		applyOpenAIFullBody(p.body, t)
	case FlavorAnthropic:
		applyAnthropicFullBody(p.body, t)
	}
}

func (p *Parser) handleLine(t *trace.Trace) {
	line := bytes.TrimRight(p.line, "\r")

	// Blank line terminates an event.
	if len(line) == 0 {
		p.event = p.event[:0]
		return
	}

	// Comments start with ':' per the SSE spec.
	if line[0] == ':' {
		return
	}

	switch {
	case bytes.HasPrefix(line, []byte("event:")):
		val := bytes.TrimSpace(line[len("event:"):])
		p.event = append(p.event[:0], val...)
	case bytes.HasPrefix(line, []byte("data:")):
		data := bytes.TrimSpace(line[len("data:"):])
		if len(data) == 0 {
			return
		}

		if bytes.Equal(data, []byte("[DONE]")) {
			return
		}

		p.dispatchData(data, t)
	}
}

func (p *Parser) dispatchData(data []byte, t *trace.Trace) {
	switch p.flavor {
	case FlavorOpenAI:
		applyOpenAIStreamFrame(data, t)
	case FlavorAnthropic:
		applyAnthropicStreamFrame(string(p.event), data, t)
	}
}
