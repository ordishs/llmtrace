package trace

import (
	"crypto/sha256"
	"encoding/hex"

	"github.com/google/uuid"
)

type Trace struct {
	TraceID string

	StartTs      float64
	FirstTokenTs float64
	EndTs        float64

	Endpoint   string
	Model      string
	Streaming  bool
	StatusCode int

	PromptTokens     int
	CompletionTokens int
	TotalTokens      int

	TTFTMs       float64
	GenMs        float64
	TokensPerSec float64

	RequestBytes  int64
	ResponseBytes int64

	ClientUA string
	Error    string

	PromptSHA256 string
	PromptPrefix string
}

func New(endpoint string) *Trace {
	return &Trace{
		TraceID:  uuid.NewString(),
		Endpoint: endpoint,
	}
}

func (t *Trace) Finalize() {
	if t.StartTs > 0 && t.FirstTokenTs > 0 {
		t.TTFTMs = (t.FirstTokenTs - t.StartTs) * 1000.0
	}

	if t.FirstTokenTs > 0 && t.EndTs > 0 {
		t.GenMs = (t.EndTs - t.FirstTokenTs) * 1000.0
	}

	if t.GenMs > 0 && t.CompletionTokens > 0 {
		t.TokensPerSec = float64(t.CompletionTokens) / (t.GenMs / 1000.0)
	}

	if t.TotalTokens == 0 && (t.PromptTokens > 0 || t.CompletionTokens > 0) {
		t.TotalTokens = t.PromptTokens + t.CompletionTokens
	}
}

func HashPrompt(raw []byte) string {
	h := sha256.Sum256(raw)
	return hex.EncodeToString(h[:])
}

func PromptPrefix(s string, n int) string {
	if len(s) <= n {
		return s
	}

	return s[:n]
}
