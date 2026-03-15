package nn

import (
	"autograd/internal/tensor"
	"autograd/internal/value"
)

const LEARNING_RATE = 0.4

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

func (l *Layer) UpdateWeights() {
	l.Weights.Data = l.Weights.Data.ApplyBinary(&l.Weights.Grad, func(x, y float64) float64 { return x - (y * LEARNING_RATE) })
	l.Bias.Data = l.Bias.Data.ApplyBinary(&l.Bias.Grad, func(x, y float64) float64 { return x - (y * LEARNING_RATE) })

	l.Weights.Grad.Data = make([]float64, len(l.Weights.Grad.Data))
	l.Bias.Grad.Data = make([]float64, len(l.Bias.Grad.Data))
}

type MLP struct {
	layers []*Layer
}

type MLPCfg struct {
	Layers []*Layer
}

func NewMLP(cfg MLPCfg) *MLP {
	return &MLP{
		layers: cfg.Layers,
	}
}

func (mlp *MLP) Inference(input *value.Value) *value.Value {
	nextInput := input

	for _, l := range mlp.layers {
		nextInput = l.Forward(nextInput)
	}

	return nextInput
}

func (mlp *MLP) UpdateWeights() {
	for _, l := range mlp.layers {
		l.UpdateWeights()
	}
}
