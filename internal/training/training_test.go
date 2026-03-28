package training

import (
	"autograd/internal/model"
	"strings"
	"testing"
)

func TestTrainingCorpusHasUsefulVolume(t *testing.T) {
	if len(TRAINING_SENTENCES) < 1000 {
		t.Fatalf("expected at least 1000 training segments, got %d", len(TRAINING_SENTENCES))
	}

	totalChars := 0
	for _, s := range TRAINING_SENTENCES {
		totalChars += len(s)
	}

	if totalChars < 250000 {
		t.Fatalf("expected at least 250000 chars of training text, got %d", totalChars)
	}
}

func TestTrainingCorpusTokenCount(t *testing.T) {
	tok := model.BuildTokenizer(TRAINING_SENTENCES, 600)

	totalTokens := 0
	for _, sentence := range TRAINING_SENTENCES {
		totalTokens += len(tok.Encode(strings.ToLower(sentence)))
	}

	if totalTokens == 0 {
		t.Fatal("expected training corpus to produce tokens")
	}

	t.Logf("training corpus total tokens: %d", totalTokens)
}
