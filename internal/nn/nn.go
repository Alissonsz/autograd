package nn

import (
	"autograd/internal/tensor"
	"autograd/internal/value"
	"math"
)

const LEARNING_RATE = 0.03

type Embedding struct {
	Weights *value.Value
}

func (e *Embedding) Parameters() []*value.Value {
	return []*value.Value{e.Weights}
}

type Layer struct {
	Weights *value.Value
	Bias    *value.Value
	Forward func(input *value.Value) *value.Value
}

func NewLayer(weights *value.Value, outSize int) *Layer {
	return &Layer{
		Weights: weights,
		Bias: &value.Value{
			Data:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Grad:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Label: "Bias",
		},
	}
}

func Linear(inSize, outSize int) *Layer {
	weights := tensor.NewHeTensor(inSize, outSize)
	w := value.NewValue(weights, "lw_linear")
	l := Layer{
		Weights: w,
		Bias: &value.Value{
			Data:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Grad:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Label: "BiasLinear",
		},
	}
	l.Forward = func(input *value.Value) *value.Value {
		w := value.Mul(input, l.Parameters()[0])
		v := value.Add(w, l.Bias)
		return v
	}

	return &l
}

func ReLU(inSize, outSize int) *Layer {
	weights := tensor.NewHeTensor(inSize, outSize)
	w := value.NewValue(weights, "lw_relu")
	l := Layer{
		Weights: w,
		Bias: &value.Value{
			Data:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Grad:  tensor.NewTensor([]int{1, outSize}, make([]float64, outSize)),
			Label: "BiasReLU",
		},
	}
	l.Forward = func(input *value.Value) *value.Value {
		w := value.Mul(input, l.Weights)
		v := value.Add(w, l.Bias)
		return value.ReLU(v)
	}

	return &l
}

func (l *Layer) Parameters() []*value.Value {
	return []*value.Value{l.Weights, l.Bias}
}

func (l *Layer) UpdateWeights() {
	l.Weights.Data = l.Weights.Data.ApplyBinary(&l.Weights.Grad, func(x, y float64) float64 { return x - (y * LEARNING_RATE) })
	l.Bias.Data = l.Bias.Data.ApplyBinary(&l.Bias.Grad, func(x, y float64) float64 { return x - (y * LEARNING_RATE) })

	l.Weights.Grad.Data = make([]float64, len(l.Weights.Grad.Data))
	l.Bias.Grad.Data = make([]float64, len(l.Bias.Grad.Data))
}

type MLP struct {
	embedding  *Embedding
	layers     []*Layer
	parameters []*value.Value
}

type MLPCfg struct {
	Embedding  *Embedding
	Layers     []*Layer
	Parameters []*value.Value
}

func NewMLP(cfg MLPCfg) *MLP {
	return &MLP{
		embedding:  cfg.Embedding,
		layers:     cfg.Layers,
		parameters: cfg.Parameters,
	}
}

func (mlp *MLP) Inference(input *value.Value) *value.Value {
	nextInput := input

	for _, l := range mlp.layers {
		nextInput = l.Forward(nextInput)
	}

	return nextInput
}

func (mlp *MLP) Parameters() []*value.Value {
	var params []*value.Value

	if mlp.embedding != nil {
		params = append(params, mlp.embedding.Parameters()...)
	}

	for _, l := range mlp.layers {
		params = append(params, l.Parameters()...)
	}

	for _, p := range mlp.parameters {
		params = append(params, p)
	}

	return params
}

func (mlp *MLP) UpdateWeights(lr float64) {
	maxNorm := 100.0
	params := mlp.Parameters()
	totalSquaredNorm := 0.0
	for _, p := range params {
		for _, g := range p.Grad.Data {
			totalSquaredNorm += g * g
		}
	}

	globalNorm := math.Sqrt(totalSquaredNorm)
	scale := 1.0
	if globalNorm > maxNorm {
		scale = maxNorm / globalNorm
	}

	for _, p := range params {
		if scale != 1.0 {
			for i := range p.Grad.Data {
				p.Grad.Data[i] *= scale
			}
		}
		for i := range p.Data.Data {
			p.Data.Data[i] -= p.Grad.Data[i] * lr
		}
		clear(p.Grad.Data)
	}
}
