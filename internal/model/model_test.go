package model

import (
	"autograd/internal/checkpoint"
	"autograd/internal/tensor"
	"autograd/internal/tokenizer"
	"reflect"
	"testing"
)

func TestNewForTrainingBuildsConfiguredBlockCount(t *testing.T) {
	tok := tokenizer.NewTokenizer()
	tok.ParseSentence("hello world hello wizard", 4)

	runtime := NewForTraining(Config{
		EmbedDim:       8,
		HeadDim:        4,
		MaxContext:     16,
		TrainingWindow: 8,
		HiddenLayer:    12,
		BlockCount:     2,
	}, tok)

	if len(runtime.Blocks) != 2 {
		t.Fatalf("len(runtime.Blocks) = %d, want 2", len(runtime.Blocks))
	}
}

func TestFromCheckpointRestoresBlocks(t *testing.T) {
	file := checkpoint.File{
		Config:    checkpoint.Config{EmbedDim: 8, HeadDim: 4, MaxContext: 16, TrainingWindow: 8, HiddenLayer: 12, BlockCount: 2, VocabSize: 2},
		Tokenizer: tokenizer.Snapshot{Tokens: map[string]int{"a": 0, "b": 1}, TokensLookup: map[int]string{0: "a", 1: "b"}},
		Model: checkpoint.Model{
			Embeddings:    checkpoint.Tensor{Shape: []int{2, 8}, Data: make([]float64, 16)},
			PosEmbeddings: checkpoint.Tensor{Shape: []int{16, 8}, Data: make([]float64, 128)},
			OutTensor:     checkpoint.Tensor{Shape: []int{8, 2}, Data: make([]float64, 16)},
			OutBias:       checkpoint.Tensor{Shape: []int{1, 2}, Data: make([]float64, 2)},
			Blocks: []checkpoint.Block{
				newCheckpointBlock(),
				newCheckpointBlock(),
			},
		},
	}

	runtime := FromCheckpoint(file)
	if len(runtime.Blocks) != 2 {
		t.Fatalf("len(runtime.Blocks) = %d, want 2", len(runtime.Blocks))
	}
}

func TestSampleTopKOnlyReturnsTopKIndices(t *testing.T) {
	row := tensor.NewTensor([]int{1, 5}, []float64{0.50, 0.30, 0.10, 0.06, 0.04})

	for range 200 {
		idx := sampleTopK(row, 2)
		if idx > 1 {
			t.Fatalf("sampled index %d outside top-k", idx)
		}
	}
}

func TestTopKIndicesOrderedByProbability(t *testing.T) {
	row := tensor.NewTensor([]int{1, 6}, []float64{0.11, 0.40, 0.05, 0.25, 0.18, 0.01})

	got := topKIndices(row, 3)
	want := []int{1, 3, 4}

	if !reflect.DeepEqual(got, want) {
		t.Fatalf("topKIndices() = %v, want %v", got, want)
	}
}

func TestArgmaxIndexReturnsHighestProbabilityIndex(t *testing.T) {
	row := tensor.NewTensor([]int{1, 5}, []float64{0.11, 0.40, 0.05, 0.25, 0.18})

	got := argmaxIndex(row)
	if got != 1 {
		t.Fatalf("argmaxIndex() = %d, want 1", got)
	}
}

func newCheckpointBlock() checkpoint.Block {
	return checkpoint.Block{
		Heads: []checkpoint.AttentionHead{
			{Q: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}, K: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}, V: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}},
			{Q: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}, K: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}, V: checkpoint.Tensor{Shape: []int{8, 4}, Data: make([]float64, 32)}},
		},
		Ln1:          checkpoint.LayerNorm{Gamma: checkpoint.Tensor{Shape: []int{1, 8}, Data: make([]float64, 8)}, Beta: checkpoint.Tensor{Shape: []int{1, 8}, Data: make([]float64, 8)}},
		Ln2:          checkpoint.LayerNorm{Gamma: checkpoint.Tensor{Shape: []int{1, 8}, Data: make([]float64, 8)}, Beta: checkpoint.Tensor{Shape: []int{1, 8}, Data: make([]float64, 8)}},
		AttentionOut: checkpoint.Tensor{Shape: []int{8, 8}, Data: make([]float64, 64)},
		Layers: []checkpoint.Layer{
			{Kind: "relu", Weights: checkpoint.Tensor{Shape: []int{8, 12}, Data: make([]float64, 96)}, Bias: checkpoint.Tensor{Shape: []int{1, 12}, Data: make([]float64, 12)}},
			{Kind: "linear", Weights: checkpoint.Tensor{Shape: []int{12, 8}, Data: make([]float64, 96)}, Bias: checkpoint.Tensor{Shape: []int{1, 8}, Data: make([]float64, 8)}},
		},
	}
}
