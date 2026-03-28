package model

import (
	"autograd/internal/checkpoint"
	"autograd/internal/nn"
	"autograd/internal/tensor"
	"autograd/internal/tokenizer"
	"autograd/internal/value"
	"math"
	"sort"
	"strconv"
	"strings"
)

type Config struct {
	EmbedDim       int
	HeadDim        int
	MaxContext     int
	TrainingWindow int
	HiddenLayer    int
	BlockCount     int
}

type AttentionHead struct {
	Q *value.Value
	K *value.Value
	V *value.Value
}

type LayerNorm struct {
	Gamma *value.Value
	Beta  *value.Value
}

type Block struct {
	Heads        []AttentionHead
	Ln1          LayerNorm
	Ln2          LayerNorm
	AttentionOut *value.Value
	Layers       []*nn.Layer
}

type Runtime struct {
	Config        Config
	Tokenizer     tokenizer.Tokenizer
	Embeddings    *value.Value
	PosEmbeddings *value.Value
	Blocks        []*Block
	OutTensor     *value.Value
	OutBias       *value.Value
	MLP           *nn.MLP
}

func DefaultConfig() Config {
	return Config{
		EmbedDim:       64,
		HeadDim:        32,
		MaxContext:     512,
		TrainingWindow: 80,
		HiddenLayer:    128,
		BlockCount:     2,
	}
}

func BuildTokenizer(trainingSentences []string, mergeCount int) tokenizer.Tokenizer {
	t := tokenizer.NewTokenizer()
	fullText := strings.Join(trainingSentences, "")
	t.ParseSentence(strings.ToLower(fullText), mergeCount)
	return t
}

func EncodeSentences(t tokenizer.Tokenizer, trainingSentences []string) [][]int {
	encodedSentences := make([][]int, 0, len(trainingSentences))
	for _, text := range trainingSentences {
		encodedSentences = append(encodedSentences, t.Encode(strings.ToLower(text)))
	}

	return encodedSentences
}

func LearningRate(iter, maxIter int) float64 {
	lr := 0.03 * math.Cos(math.Pi*float64(iter)/float64(maxIter)/2)
	if lr < 0.003 {
		return 0.003
	}

	return lr
}

func NewForTraining(cfg Config, tok tokenizer.Tokenizer) *Runtime {
	vocabSize := len(tok.Vocabulary())
	embedTensor := tensor.NewTensor([]int{vocabSize, cfg.EmbedDim}, make([]float64, vocabSize*cfg.EmbedDim))
	embedTensor.FillRand(-0.01, 0.01)
	embeddings := value.NewValue(embedTensor, "embeddings")
	posEmbeddings := value.NewValue(tensor.NewHeTensor(cfg.MaxContext, cfg.EmbedDim), "pos_embed")
	outTensor := value.NewValue(tensor.NewHeTensor(cfg.EmbedDim, vocabSize), "out")
	outBias := value.NewValue(tensor.NewTensor([]int{1, vocabSize}, make([]float64, vocabSize)), "out_bias")

	blocks := make([]*Block, 0, cfg.BlockCount)
	for i := range cfg.BlockCount {
		blocks = append(blocks, newBlock(cfg, i+1))
	}

	runtime := &Runtime{
		Config:        cfg,
		Tokenizer:     tok,
		Embeddings:    embeddings,
		PosEmbeddings: posEmbeddings,
		Blocks:        blocks,
		OutTensor:     outTensor,
		OutBias:       outBias,
	}
	runtime.MLP = newMLP(runtime)

	return runtime
}

func FromCheckpoint(file checkpoint.File) *Runtime {
	cfg := Config{
		EmbedDim:       file.Config.EmbedDim,
		HeadDim:        file.Config.HeadDim,
		MaxContext:     file.Config.MaxContext,
		TrainingWindow: file.Config.TrainingWindow,
		HiddenLayer:    file.Config.HiddenLayer,
		BlockCount:     file.Config.BlockCount,
	}
	if cfg.BlockCount == 0 {
		cfg.BlockCount = len(file.Model.Blocks)
	}

	runtime := &Runtime{
		Config:        cfg,
		Tokenizer:     tokenizer.NewFromSnapshot(file.Tokenizer),
		Embeddings:    newValueFromCheckpoint(file.Model.Embeddings, "embeddings"),
		PosEmbeddings: newValueFromCheckpoint(file.Model.PosEmbeddings, "pos_embed"),
		OutTensor:     newValueFromCheckpoint(file.Model.OutTensor, "out"),
		OutBias:       newValueFromCheckpoint(file.Model.OutBias, "out_bias"),
		Blocks:        make([]*Block, 0, len(file.Model.Blocks)),
	}

	for i, blockState := range file.Model.Blocks {
		runtime.Blocks = append(runtime.Blocks, blockFromCheckpoint(blockState, i))
	}

	runtime.MLP = newMLP(runtime)
	return runtime
}

func (r *Runtime) Checkpoint() checkpoint.File {
	blocks := make([]checkpoint.Block, 0, len(r.Blocks))
	for _, block := range r.Blocks {
		blocks = append(blocks, checkpointBlock(block))
	}

	return checkpoint.File{
		Config: checkpoint.Config{
			EmbedDim:       r.Config.EmbedDim,
			HeadDim:        r.Config.HeadDim,
			MaxContext:     r.Config.MaxContext,
			TrainingWindow: r.Config.TrainingWindow,
			HiddenLayer:    r.Config.HiddenLayer,
			BlockCount:     r.Config.BlockCount,
			VocabSize:      len(r.Tokenizer.Vocabulary()),
		},
		Tokenizer: r.Tokenizer.Snapshot(),
		Model: checkpoint.Model{
			Embeddings:    tensorCheckpoint(r.Embeddings.Data),
			PosEmbeddings: tensorCheckpoint(r.PosEmbeddings.Data),
			OutTensor:     tensorCheckpoint(r.OutTensor.Data),
			OutBias:       tensorCheckpoint(r.OutBias.Data),
			Blocks:        blocks,
		},
	}
}

func (ah AttentionHead) Attention(input *value.Value) *value.Value {
	xQ := value.Mul(input, ah.Q)
	xK := value.Mul(input, ah.K)
	xV := value.Mul(input, ah.V)

	context := attentionContext(xQ, xK, xV, ah.K)
	return context
}

func (r *Runtime) GetLogits(input *value.Value) *value.Value {
	logits := value.Add(value.Mul(input, r.OutTensor), r.OutBias)
	logits.Label = "logits"

	return logits
}

func (r *Runtime) Logits(tokenIDs []int) *value.Value {
	encoded := value.EmbeddingLookup(r.Embeddings, tokenIDs)
	posLookup := value.EmbeddingLookup(r.PosEmbeddings, arrayTo(len(tokenIDs)))
	x := value.Add(encoded, posLookup)
	for _, block := range r.Blocks {
		x = r.applyBlock(block, x)
	}
	logits := value.Add(value.Mul(x, r.OutTensor), r.OutBias)
	logits.Label = "logits"

	return logits
}

type GenerateOptions struct {
	Greedy bool
}

func (r *Runtime) Generate(prompt string, steps int, options GenerateOptions) string {
	current := prompt
	generated := strings.Builder{}
	for range steps {
		tokens := r.Tokenizer.Encode(strings.ToLower(current))
		if len(tokens) > 21 {
			tokens = tokens[len(tokens)-22:]
		}
		logits := r.Logits(tokens)
		scaledLogits := value.Div(logits, 0.8)
		probs := value.Softmax(scaledLogits)
		row := probs.Data.GetRow(probs.Data.Rows() - 1)
		nextIdx := sampleTopK(row, 20)
		if options.Greedy {
			nextIdx = argmaxIndex(row)
		}
		token := r.Tokenizer.IdToToken(nextIdx)
		generated.WriteString(strings.TrimPrefix(token, "<w>"))
		current += token
	}

	return generated.String()
}

type scoredToken struct {
	idx  int
	prob float64
}

type NextTokenCandidate struct {
	Token       string
	Probability float64
}

func argmaxIndex(row tensor.Tensor) int {
	bestIdx := 0
	bestProb := row.Data[0]
	for i := 1; i < len(row.Data); i++ {
		if row.Data[i] > bestProb {
			bestIdx = i
			bestProb = row.Data[i]
		}
	}
	return bestIdx
}

func (r *Runtime) TopNextTokens(prompt string, k int) []NextTokenCandidate {
	tokens := r.Tokenizer.Encode(strings.ToLower(prompt))
	if len(tokens) == 0 {
		return nil
	}

	logits := r.Logits(tokens)
	scaledLogits := value.Div(logits, 0.8)
	probs := value.Softmax(scaledLogits)
	row := probs.Data.GetRow(probs.Data.Rows() - 1)
	indices := topKIndices(row, k)

	result := make([]NextTokenCandidate, 0, len(indices))
	for _, idx := range indices {
		result = append(result, NextTokenCandidate{
			Token:       r.Tokenizer.IdToToken(idx),
			Probability: row.Data[idx],
		})
	}

	return result
}

func topKIndices(row tensor.Tensor, k int) []int {
	if k <= 0 || k >= len(row.Data) {
		indices := make([]int, len(row.Data))
		for i := range row.Data {
			indices[i] = i
		}
		return indices
	}

	top := make([]scoredToken, len(row.Data))
	for i, p := range row.Data {
		top[i] = scoredToken{idx: i, prob: p}
	}

	sort.Slice(top, func(i, j int) bool {
		return top[i].prob > top[j].prob
	})

	indices := make([]int, k)
	for i := range k {
		indices[i] = top[i].idx
	}
	return indices
}

func sampleTopK(row tensor.Tensor, k int) int {
	if k <= 0 || k >= len(row.Data) {
		return row.Sample()
	}
	indices := topKIndices(row, k)
	total := 0.0
	for _, idx := range indices {
		total += row.Data[idx]
	}
	if total <= 0 {
		return indices[0]
	}

	norm := make([]float64, k)
	for i, idx := range indices {
		norm[i] = row.Data[idx] / total
	}

	choices := tensor.NewTensor([]int{1, k}, norm)
	choice := choices.Sample()
	return indices[choice]
}

func attentionHead(embedDim, headDim int, suffix string) (*value.Value, *value.Value, *value.Value) {
	q := value.NewValue(tensor.NewHeTensor(embedDim, headDim), "w_q_"+suffix)
	k := value.NewValue(tensor.NewHeTensor(embedDim, headDim), "w_k_"+suffix)
	v := value.NewValue(tensor.NewHeTensor(embedDim, headDim), "w_v_"+suffix)
	return q, k, v
}

func layerNormParams(embedDim int, prefix string) (*value.Value, *value.Value) {
	ones := make([]float64, embedDim)
	for i := range ones {
		ones[i] = 1.0
	}

	return value.NewValue(tensor.NewTensor([]int{1, embedDim}, ones), prefix+"_gamma"),
		value.NewValue(tensor.NewTensor([]int{1, embedDim}, make([]float64, embedDim)), prefix+"_beta")
}

func newMLP(r *Runtime) *nn.MLP {
	params := []*value.Value{r.PosEmbeddings, r.OutBias, r.OutTensor}
	for _, block := range r.Blocks {
		for _, head := range block.Heads {
			params = append(params, head.Q, head.K, head.V)
		}
		params = append(params,
			block.Ln1.Gamma, block.Ln1.Beta,
			block.Ln2.Gamma, block.Ln2.Beta,
			block.AttentionOut,
		)
		for _, layer := range block.Layers {
			params = append(params, layer.Parameters()...)
		}
	}

	return nn.NewMLP(nn.MLPCfg{
		Embedding:  &nn.Embedding{Weights: r.Embeddings},
		Parameters: params,
	})
}

func newBlock(cfg Config, index int) *Block {
	q1, k1, v1 := attentionHead(cfg.EmbedDim, cfg.HeadDim, "b"+strconv.Itoa(index)+"_1")
	q2, k2, v2 := attentionHead(cfg.EmbedDim, cfg.HeadDim, "b"+strconv.Itoa(index)+"_2")
	lnGamma1, lnBeta1 := layerNormParams(cfg.EmbedDim, "b"+strconv.Itoa(index)+"_ln1")
	lnGamma2, lnBeta2 := layerNormParams(cfg.EmbedDim, "b"+strconv.Itoa(index)+"_ln2")
	return &Block{
		Heads:        []AttentionHead{{Q: q1, K: k1, V: v1}, {Q: q2, K: k2, V: v2}},
		Ln1:          LayerNorm{Gamma: lnGamma1, Beta: lnBeta1},
		Ln2:          LayerNorm{Gamma: lnGamma2, Beta: lnBeta2},
		AttentionOut: value.NewValue(tensor.NewHeTensor(cfg.EmbedDim, cfg.EmbedDim), "b"+strconv.Itoa(index)+"_attention_out"),
		Layers: []*nn.Layer{
			nn.ReLU(cfg.EmbedDim, cfg.HiddenLayer),
			nn.Linear(cfg.HiddenLayer, cfg.EmbedDim),
		},
	}
}

func blockFromCheckpoint(src checkpoint.Block, index int) *Block {
	heads := make([]AttentionHead, 0, len(src.Heads))
	for headIdx, head := range src.Heads {
		heads = append(heads, AttentionHead{
			Q: newValueFromCheckpoint(head.Q, "b"+strconv.Itoa(index+1)+"_q_"+strconv.Itoa(headIdx+1)),
			K: newValueFromCheckpoint(head.K, "b"+strconv.Itoa(index+1)+"_k_"+strconv.Itoa(headIdx+1)),
			V: newValueFromCheckpoint(head.V, "b"+strconv.Itoa(index+1)+"_v_"+strconv.Itoa(headIdx+1)),
		})
	}
	layers := make([]*nn.Layer, 0, len(src.Layers))
	for _, layerState := range src.Layers {
		weights := newValueFromCheckpoint(layerState.Weights, layerState.Kind+"_weights")
		bias := newValueFromCheckpoint(layerState.Bias, layerState.Kind+"_bias")
		layers = append(layers, newLayer(layerState.Kind, weights, bias))
	}
	return &Block{
		Heads:        heads,
		Ln1:          LayerNorm{Gamma: newValueFromCheckpoint(src.Ln1.Gamma, "b"+strconv.Itoa(index+1)+"_ln1_gamma"), Beta: newValueFromCheckpoint(src.Ln1.Beta, "b"+strconv.Itoa(index+1)+"_ln1_beta")},
		Ln2:          LayerNorm{Gamma: newValueFromCheckpoint(src.Ln2.Gamma, "b"+strconv.Itoa(index+1)+"_ln2_gamma"), Beta: newValueFromCheckpoint(src.Ln2.Beta, "b"+strconv.Itoa(index+1)+"_ln2_beta")},
		AttentionOut: newValueFromCheckpoint(src.AttentionOut, "b"+strconv.Itoa(index+1)+"_attention_out"),
		Layers:       layers,
	}
}

func checkpointBlock(block *Block) checkpoint.Block {
	heads := make([]checkpoint.AttentionHead, 0, len(block.Heads))
	for _, head := range block.Heads {
		heads = append(heads, checkpoint.AttentionHead{
			Q: tensorCheckpoint(head.Q.Data),
			K: tensorCheckpoint(head.K.Data),
			V: tensorCheckpoint(head.V.Data),
		})
	}
	layers := make([]checkpoint.Layer, 0, len(block.Layers))
	for _, layer := range block.Layers {
		layers = append(layers, checkpoint.Layer{Kind: layerKind(layer), Weights: tensorCheckpoint(layer.Weights.Data), Bias: tensorCheckpoint(layer.Bias.Data)})
	}
	return checkpoint.Block{
		Heads:        heads,
		Ln1:          checkpoint.LayerNorm{Gamma: tensorCheckpoint(block.Ln1.Gamma.Data), Beta: tensorCheckpoint(block.Ln1.Beta.Data)},
		Ln2:          checkpoint.LayerNorm{Gamma: tensorCheckpoint(block.Ln2.Gamma.Data), Beta: tensorCheckpoint(block.Ln2.Beta.Data)},
		AttentionOut: tensorCheckpoint(block.AttentionOut.Data),
		Layers:       layers,
	}
}

func (r *Runtime) applyBlock(block *Block, x *value.Value) *value.Value {
	normed := value.LayerNorm(x, block.Ln1.Gamma, block.Ln1.Beta)
	attn := r.blockAttention(block, normed)
	x = value.Add(x, attn)
	normed = value.LayerNorm(x, block.Ln2.Gamma, block.Ln2.Beta)
	ff := runLayers(block.Layers, normed)
	return value.Add(x, ff)
}

func (r *Runtime) blockAttention(block *Block, input *value.Value) *value.Value {
	if len(block.Heads) == 0 {
		return input
	}
	var context *value.Value
	for i, head := range block.Heads {
		headContext := head.Attention(input)
		if i == 0 {
			context = headContext
			continue
		}
		context = value.Concat(context, headContext)
	}
	return value.Mul(context, block.AttentionOut)
}

func runLayers(layers []*nn.Layer, input *value.Value) *value.Value {
	next := input
	for _, layer := range layers {
		next = layer.Forward(next)
	}
	return next
}

func newLayer(kind string, weights *value.Value, bias *value.Value) *nn.Layer {
	layer := &nn.Layer{Weights: weights, Bias: bias}
	switch kind {
	case "relu":
		layer.Forward = func(input *value.Value) *value.Value {
			return value.ReLU(value.Add(value.Mul(input, layer.Weights), layer.Bias))
		}
	default:
		layer.Forward = func(input *value.Value) *value.Value {
			return value.Add(value.Mul(input, layer.Weights), layer.Bias)
		}
	}

	return layer
}

func layerKind(layer *nn.Layer) string {
	if strings.Contains(layer.Weights.Label, "relu") || strings.Contains(layer.Bias.Label, "ReLU") {
		return "relu"
	}

	return "linear"
}

func attentionContext(q *value.Value, k *value.Value, v *value.Value, keyWeights *value.Value) *value.Value {
	scores := value.Mul(q, value.Transpose(k))
	scaled := value.Div(scores, math.Sqrt(float64(keyWeights.Data.Cols())))
	topMask := tensor.TopMasked(scores.Data.Shape)
	maskedScores := value.Add(scaled, value.NewValue(topMask, "mask"))
	weights := value.Softmax(maskedScores)
	return value.Mul(weights, v)
}

func arrayTo(x int) []int {
	list := make([]int, x)
	for i := range x {
		list[i] = i
	}

	return list
}

func tensorCheckpoint(t tensor.Tensor) checkpoint.Tensor {
	shape := make([]int, len(t.Shape))
	copy(shape, t.Shape)
	data := make([]float64, len(t.Data))
	copy(data, t.Data)

	return checkpoint.Tensor{Shape: shape, Data: data}
}

func newValueFromCheckpoint(src checkpoint.Tensor, label string) *value.Value {
	shape := make([]int, len(src.Shape))
	copy(shape, src.Shape)
	data := make([]float64, len(src.Data))
	copy(data, src.Data)
	return value.NewValue(tensor.NewTensor(shape, data), label)
}
