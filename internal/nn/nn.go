package nn

import (
	"autograd/internal/value"
	"fmt"
)

const LEARNING_RATE = 0.1

type Neuron struct {
	bias    *value.Value
	params  []*value.Value
	Forward func(input []*value.Value) *value.Value
}

type NeuronCfg struct {
	Bias    float64
	Params  []*value.Value
	Forward func(input []*value.Value) *value.Value
}

func (n *Neuron) Params() []*value.Value {
	return n.params
}

func (n *Neuron) Bias() *value.Value {
	return n.bias
}

func (n *Neuron) UpdateParams() {
	for i, p := range n.params {
		n.params[i].Data -= p.Grad * LEARNING_RATE
	}

	n.bias.Data -= n.bias.Grad * LEARNING_RATE
}

func NewNeuron(cfg NeuronCfg) *Neuron {
	return &Neuron{
		bias:    value.NewValue(cfg.Bias, "bias"),
		params:  cfg.Params,
		Forward: cfg.Forward,
	}
}

type Layer struct {
	neurons []*Neuron
}

type LayerCfg struct {
	Neurons []*Neuron
}

func NewLayer(cfg LayerCfg) *Layer {
	return &Layer{
		neurons: cfg.Neurons,
	}
}

func (l *Layer) Forward(input []*value.Value) []*value.Value {
	var vals []*value.Value
	for _, n := range l.neurons {
		vals = append(vals, n.Forward(input))
	}

	return vals
}

func (l *Layer) UpdateWeights() {
	for _, n := range l.neurons {
		n.UpdateParams()
	}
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

func (mlp *MLP) Inference(input []float64) []*value.Value {
	var vals []*value.Value
	for i, v := range input {
		vals = append(vals, value.NewValue(v, fmt.Sprintf("x%d", i)))
	}

	nextInput := vals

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
