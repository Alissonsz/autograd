package checkpoint

import (
	"autograd/internal/tokenizer"
	"path/filepath"
	"reflect"
	"testing"
)

func TestSaveLoadRoundTrip(t *testing.T) {
	tok := tokenizer.NewTokenizer()
	tok.ParseSentence("hello world hello wizard", 4)

	file := File{
		Config: Config{
			EmbedDim:       8,
			HeadDim:        4,
			MaxContext:     16,
			TrainingWindow: 8,
			HiddenLayer:    12,
			BlockCount:     2,
			VocabSize:      len(tok.Vocabulary()),
		},
		Tokenizer: tok.Snapshot(),
		Model: Model{
			Embeddings:    Tensor{Shape: []int{2, 3}, Data: []float64{1, 2, 3, 4, 5, 6}},
			PosEmbeddings: Tensor{Shape: []int{2, 3}, Data: []float64{6, 5, 4, 3, 2, 1}},
			OutTensor:     Tensor{Shape: []int{3, 5}, Data: []float64{1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3}},
			OutBias:       Tensor{Shape: []int{1, 5}, Data: []float64{0, 1, 2, 3, 4}},
			Blocks: []Block{
				{
					Heads: []AttentionHead{
						{Q: Tensor{Shape: []int{3, 2}, Data: []float64{1, 0, 0, 1, 1, 1}}, K: Tensor{Shape: []int{3, 2}, Data: []float64{2, 0, 0, 2, 2, 2}}, V: Tensor{Shape: []int{3, 2}, Data: []float64{3, 0, 0, 3, 3, 3}}},
						{Q: Tensor{Shape: []int{3, 2}, Data: []float64{4, 0, 0, 4, 4, 4}}, K: Tensor{Shape: []int{3, 2}, Data: []float64{5, 0, 0, 5, 5, 5}}, V: Tensor{Shape: []int{3, 2}, Data: []float64{6, 0, 0, 6, 6, 6}}},
					},
					Ln1:          LayerNorm{Gamma: Tensor{Shape: []int{1, 3}, Data: []float64{1, 1, 1}}, Beta: Tensor{Shape: []int{1, 3}, Data: []float64{0, 0, 0}}},
					Ln2:          LayerNorm{Gamma: Tensor{Shape: []int{1, 3}, Data: []float64{1, 1, 1}}, Beta: Tensor{Shape: []int{1, 3}, Data: []float64{0, 0, 0}}},
					AttentionOut: Tensor{Shape: []int{3, 3}, Data: []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}},
					Layers: []Layer{
						{Kind: "relu", Weights: Tensor{Shape: []int{3, 4}, Data: []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}, Bias: Tensor{Shape: []int{1, 4}, Data: []float64{1, 2, 3, 4}}},
						{Kind: "linear", Weights: Tensor{Shape: []int{4, 3}, Data: []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}, Bias: Tensor{Shape: []int{1, 3}, Data: []float64{4, 5, 6}}},
					},
				},
				{
					Heads: []AttentionHead{
						{Q: Tensor{Shape: []int{3, 2}, Data: []float64{7, 0, 0, 7, 7, 7}}, K: Tensor{Shape: []int{3, 2}, Data: []float64{8, 0, 0, 8, 8, 8}}, V: Tensor{Shape: []int{3, 2}, Data: []float64{9, 0, 0, 9, 9, 9}}},
						{Q: Tensor{Shape: []int{3, 2}, Data: []float64{10, 0, 0, 10, 10, 10}}, K: Tensor{Shape: []int{3, 2}, Data: []float64{11, 0, 0, 11, 11, 11}}, V: Tensor{Shape: []int{3, 2}, Data: []float64{12, 0, 0, 12, 12, 12}}},
					},
					Ln1:          LayerNorm{Gamma: Tensor{Shape: []int{1, 3}, Data: []float64{1, 1, 1}}, Beta: Tensor{Shape: []int{1, 3}, Data: []float64{1, 1, 1}}},
					Ln2:          LayerNorm{Gamma: Tensor{Shape: []int{1, 3}, Data: []float64{2, 2, 2}}, Beta: Tensor{Shape: []int{1, 3}, Data: []float64{0, 1, 0}}},
					AttentionOut: Tensor{Shape: []int{3, 3}, Data: []float64{2, 0, 0, 0, 2, 0, 0, 0, 2}},
					Layers: []Layer{
						{Kind: "relu", Weights: Tensor{Shape: []int{3, 4}, Data: []float64{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}}, Bias: Tensor{Shape: []int{1, 4}, Data: []float64{2, 3, 4, 5}}},
						{Kind: "linear", Weights: Tensor{Shape: []int{4, 3}, Data: []float64{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}}, Bias: Tensor{Shape: []int{1, 3}, Data: []float64{5, 6, 7}}},
					},
				},
			},
		},
	}

	path := filepath.Join(t.TempDir(), "weights.json")
	if err := Save(path, file); err != nil {
		t.Fatalf("save failed: %v", err)
	}

	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("load failed: %v", err)
	}

	if !reflect.DeepEqual(file.Config, loaded.Config) {
		t.Fatalf("config mismatch: %#v != %#v", file.Config, loaded.Config)
	}

	if !reflect.DeepEqual(file.Tokenizer, loaded.Tokenizer) {
		t.Fatalf("tokenizer mismatch: %#v != %#v", file.Tokenizer, loaded.Tokenizer)
	}

	if !reflect.DeepEqual(file.Model, loaded.Model) {
		t.Fatalf("model mismatch: %#v != %#v", file.Model, loaded.Model)
	}
}
