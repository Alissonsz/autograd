package checkpoint

import (
	"autograd/internal/tokenizer"
	"encoding/json"
	"os"
)

type Config struct {
	EmbedDim       int `json:"embed_dim"`
	HeadDim        int `json:"head_dim"`
	MaxContext     int `json:"max_context"`
	TrainingWindow int `json:"training_window"`
	HiddenLayer    int `json:"hidden_layer"`
	BlockCount     int `json:"block_count"`
	VocabSize      int `json:"vocab_size"`
}

type Tensor struct {
	Shape []int     `json:"shape"`
	Data  []float64 `json:"data"`
}

type Layer struct {
	Kind    string `json:"kind"`
	Weights Tensor `json:"weights"`
	Bias    Tensor `json:"bias"`
}

type AttentionHead struct {
	Q Tensor `json:"q"`
	K Tensor `json:"k"`
	V Tensor `json:"v"`
}

type LayerNorm struct {
	Gamma Tensor `json:"gamma"`
	Beta  Tensor `json:"beta"`
}

type Block struct {
	Heads        []AttentionHead `json:"heads"`
	Ln1          LayerNorm       `json:"ln1"`
	Ln2          LayerNorm       `json:"ln2"`
	AttentionOut Tensor          `json:"attention_out"`
	Layers       []Layer         `json:"layers"`
}

type Model struct {
	Embeddings    Tensor  `json:"embeddings"`
	PosEmbeddings Tensor  `json:"pos_embeddings"`
	OutTensor     Tensor  `json:"out_tensor"`
	OutBias       Tensor  `json:"out_bias"`
	Blocks        []Block `json:"blocks"`
}

type File struct {
	Config    Config             `json:"config"`
	Tokenizer tokenizer.Snapshot `json:"tokenizer"`
	Model     Model              `json:"model"`
}

func Save(path string, file File) error {
	payload, err := json.MarshalIndent(file, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(path, payload, 0o644)
}

func Load(path string) (File, error) {
	var file File
	payload, err := os.ReadFile(path)
	if err != nil {
		return file, err
	}

	err = json.Unmarshal(payload, &file)
	return file, err
}
