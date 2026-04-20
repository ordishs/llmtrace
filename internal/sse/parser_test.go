package sse

import (
	"testing"

	"github.com/ordishs/llmtrace/internal/trace"
)

func TestOpenAIStreamingIncludeUsage(t *testing.T) {
	// Simulate a streaming response that ends with a usage frame (the shape
	// oMLX/OpenAI produce when stream_options.include_usage=true).
	frames := []string{
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{"content":"hi"}}]}`,
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{"content":" there"}}]}`,
		`data: {"id":"1","model":"gpt-4o","choices":[{"delta":{}}],"usage":{"prompt_tokens":12,"completion_tokens":7,"total_tokens":19}}`,
		`data: [DONE]`,
	}

	p := NewParser(FlavorOpenAI, true)
	tr := &trace.Trace{}

	for _, f := range frames {
		p.Feed([]byte(f+"\n\n"), tr)
	}

	p.Close(tr)

	if tr.Model != "gpt-4o" {
		t.Errorf("model: want gpt-4o, got %q", tr.Model)
	}

	if tr.PromptTokens != 12 {
		t.Errorf("prompt_tokens: want 12, got %d", tr.PromptTokens)
	}

	if tr.CompletionTokens != 7 {
		t.Errorf("completion_tokens: want 7, got %d", tr.CompletionTokens)
	}

	if tr.TotalTokens != 19 {
		t.Errorf("total_tokens: want 19, got %d", tr.TotalTokens)
	}
}

func TestOpenAIStreamingChunkedBytes(t *testing.T) {
	// Feed the same data split across arbitrary byte boundaries; parser must
	// produce identical results to the whole-frame case.
	full := "" +
		"data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n" +
		"data: {\"model\":\"m\",\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7}}\n\n" +
		"data: [DONE]\n\n"

	p := NewParser(FlavorOpenAI, true)
	tr := &trace.Trace{}

	b := []byte(full)
	for i := 0; i < len(b); i += 3 {
		end := i + 3
		if end > len(b) {
			end = len(b)
		}

		p.Feed(b[i:end], tr)
	}

	p.Close(tr)

	if tr.PromptTokens != 3 || tr.CompletionTokens != 4 || tr.TotalTokens != 7 {
		t.Errorf("tokens: got prompt=%d completion=%d total=%d", tr.PromptTokens, tr.CompletionTokens, tr.TotalTokens)
	}
}

func TestOpenAINonStreamingFullBody(t *testing.T) {
	body := `{"id":"x","model":"gpt-4o-mini","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16}}`

	p := NewParser(FlavorOpenAI, false)
	tr := &trace.Trace{}

	p.Feed([]byte(body[:20]), tr)
	p.Feed([]byte(body[20:]), tr)
	p.Close(tr)

	if tr.Model != "gpt-4o-mini" {
		t.Errorf("model: want gpt-4o-mini, got %q", tr.Model)
	}

	if tr.PromptTokens != 11 {
		t.Errorf("prompt_tokens: want 11, got %d", tr.PromptTokens)
	}

	if tr.CompletionTokens != 5 {
		t.Errorf("completion_tokens: want 5, got %d", tr.CompletionTokens)
	}
}

func TestAnthropicStreaming(t *testing.T) {
	// Anthropic: message_start carries input_tokens + initial output_tokens;
	// message_delta carries the final output_tokens.
	stream := "" +
		"event: message_start\n" +
		`data: {"type":"message_start","message":{"model":"claude-3-5-sonnet","usage":{"input_tokens":42,"output_tokens":1}}}` + "\n\n" +
		"event: content_block_start\n" +
		`data: {"type":"content_block_start"}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","usage":{"output_tokens":17}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"

	p := NewParser(FlavorAnthropic, true)
	tr := &trace.Trace{}

	p.Feed([]byte(stream), tr)
	p.Close(tr)

	if tr.Model != "claude-3-5-sonnet" {
		t.Errorf("model: want claude-3-5-sonnet, got %q", tr.Model)
	}

	if tr.PromptTokens != 42 {
		t.Errorf("prompt_tokens: want 42, got %d", tr.PromptTokens)
	}

	if tr.CompletionTokens != 17 {
		t.Errorf("completion_tokens: want 17, got %d", tr.CompletionTokens)
	}
}

func TestAnthropicNonStreamingFullBody(t *testing.T) {
	body := `{"id":"m1","model":"claude-3-haiku","usage":{"input_tokens":22,"output_tokens":9}}`

	p := NewParser(FlavorAnthropic, false)
	tr := &trace.Trace{}

	p.Feed([]byte(body), tr)
	p.Close(tr)

	if tr.PromptTokens != 22 || tr.CompletionTokens != 9 {
		t.Errorf("tokens: got prompt=%d completion=%d", tr.PromptTokens, tr.CompletionTokens)
	}
}

func TestMalformedAndTruncatedSSE(t *testing.T) {
	// Must not panic on any of these inputs.
	cases := []string{
		"",
		"\n\n\n",
		"data: {not json}\n\n",
		"data: {\"partial\": ",                 // truncated JSON
		"event: message_start\ndata: {bogus\n", // no terminator, bad json
		"data:\n\n",                            // empty data
		": this is a comment only\n\n",         // comment
		"random\r\nfree-form\r\ntext\r\nwith no colons", // no SSE structure
		"data: {}\n\n",
	}

	for _, c := range cases {
		p := NewParser(FlavorOpenAI, true)
		tr := &trace.Trace{}
		p.Feed([]byte(c), tr)
		p.Close(tr)
	}

	for _, c := range cases {
		p := NewParser(FlavorAnthropic, true)
		tr := &trace.Trace{}
		p.Feed([]byte(c), tr)
		p.Close(tr)
	}
}

func TestRawFlavorNoParsing(t *testing.T) {
	p := NewParser(FlavorRaw, true)
	tr := &trace.Trace{}

	p.Feed([]byte(`data: {"usage":{"prompt_tokens":1}}`+"\n\n"), tr)
	p.Close(tr)

	if tr.PromptTokens != 0 {
		t.Errorf("raw flavor must not parse: got prompt_tokens=%d", tr.PromptTokens)
	}
}
