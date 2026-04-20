package sse

import (
	"encoding/json"

	"github.com/ordishs/llmtrace/internal/trace"
)

// Anthropic message_start frame:
//   {"type":"message_start","message":{"model":"...","usage":{"input_tokens":N,"output_tokens":M}}}
// message_delta frame:
//   {"type":"message_delta","usage":{"output_tokens":M}}
// Non-streaming full body:
//   {"model":"...","usage":{"input_tokens":N,"output_tokens":M}}

type anthropicUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

type anthropicMessage struct {
	Model string          `json:"model"`
	Usage *anthropicUsage `json:"usage"`
}

type anthropicFrame struct {
	Type    string            `json:"type"`
	Message *anthropicMessage `json:"message"`
	Usage   *anthropicUsage   `json:"usage"`
	Model   string            `json:"model"`
}

type anthropicFullResponse struct {
	Model string          `json:"model"`
	Usage *anthropicUsage `json:"usage"`
}

func applyAnthropicStreamFrame(event string, data []byte, t *trace.Trace) {
	var f anthropicFrame
	if err := json.Unmarshal(data, &f); err != nil {
		return
	}

	kind := event
	if kind == "" {
		kind = f.Type
	}

	switch kind {
	case "message_start":
		if f.Message != nil {
			if t.Model == "" && f.Message.Model != "" {
				t.Model = f.Message.Model
			}

			if f.Message.Usage != nil {
				t.PromptTokens = f.Message.Usage.InputTokens
				t.CompletionTokens = f.Message.Usage.OutputTokens
			}
		}
	case "message_delta":
		if f.Usage != nil {
			if f.Usage.OutputTokens > 0 {
				t.CompletionTokens = f.Usage.OutputTokens
			}

			if f.Usage.InputTokens > 0 {
				t.PromptTokens = f.Usage.InputTokens
			}
		}
	}
}

func applyAnthropicFullBody(body []byte, t *trace.Trace) {
	var r anthropicFullResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return
	}

	if t.Model == "" && r.Model != "" {
		t.Model = r.Model
	}

	if r.Usage != nil {
		t.PromptTokens = r.Usage.InputTokens
		t.CompletionTokens = r.Usage.OutputTokens
	}
}
