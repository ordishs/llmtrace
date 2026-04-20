package sse

import (
	"encoding/json"

	"github.com/ordishs/llmtrace/internal/trace"
)

// openAIUsage mirrors the OpenAI usage object found in both streaming and
// non-streaming responses.
type openAIUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type openAIStreamFrame struct {
	Model string       `json:"model"`
	Usage *openAIUsage `json:"usage"`
}

type openAIFullResponse struct {
	Model string       `json:"model"`
	Usage *openAIUsage `json:"usage"`
}

func applyOpenAIStreamFrame(data []byte, t *trace.Trace) {
	var f openAIStreamFrame
	if err := json.Unmarshal(data, &f); err != nil {
		return
	}

	if t.Model == "" && f.Model != "" {
		t.Model = f.Model
	}

	if f.Usage != nil {
		t.PromptTokens = f.Usage.PromptTokens
		t.CompletionTokens = f.Usage.CompletionTokens
		t.TotalTokens = f.Usage.TotalTokens
	}
}

func applyOpenAIFullBody(body []byte, t *trace.Trace) {
	var r openAIFullResponse
	if err := json.Unmarshal(body, &r); err != nil {
		return
	}

	if t.Model == "" && r.Model != "" {
		t.Model = r.Model
	}

	if r.Usage != nil {
		t.PromptTokens = r.Usage.PromptTokens
		t.CompletionTokens = r.Usage.CompletionTokens
		t.TotalTokens = r.Usage.TotalTokens
	}
}
