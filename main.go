package main

import (
	"autograd/internal/nn"
	"autograd/internal/value"
	"fmt"
	"math/rand/v2"
	"slices"
)

func randFloat(min, max float64) float64 {
	return min + (max-min)*rand.Float64()
}

var trainingSet = [4][3]float64{
	{1, 0, 1},
	{0, 0, 0},
	{1, 1, 0},
	{0, 1, 1},
}

func main() {
	n1 := nn.NewNeuron(nn.NeuronCfg{
		Bias:   0.0,
		Params: []*value.Value{value.NewValue(randFloat(-0.5, 0.5), "n0w0"), value.NewValue(randFloat(-0.5, 0.5), "n0w1")},
	})

	n1.Forward = func(input []*value.Value) *value.Value {
		var terms []*value.Value
		params := n1.Params()
		for i, in := range input {
			params[i].Label = fmt.Sprintf("n%dw%d", 1, i)
			n1vi := value.Mul(in, params[i])
			n1vi.Label = fmt.Sprintf("n1v%d", i)
			terms = append(terms, n1vi)
		}

		var sum *value.Value
		for i := range terms {
			if sum == nil {
				sum = terms[i]
			} else {
				sum = value.Sum(sum, terms[i])
				sum.Label = fmt.Sprintf("n1s%d", i)
			}
		}

		bias := n1.Bias()
		bias.Label = "bn1"
		r := value.Tanh(value.Sum(sum, bias))
		r.Label = "h1"
		return r
	}

	n2 := nn.NewNeuron(nn.NeuronCfg{
		Bias:   0.0,
		Params: []*value.Value{value.NewValue(randFloat(-0.5, 0.5), "n1w0"), value.NewValue(randFloat(-0.5, 0.5), "n1w1")},
	})

	n2.Forward = func(input []*value.Value) *value.Value {
		var terms []*value.Value
		params := n2.Params()
		for i := range input {
			n2vi := value.Mul(input[i], params[i])
			terms = append(terms, n2vi)
		}

		var sum *value.Value
		for i := range terms {
			if sum == nil {
				sum = terms[i]
			} else {
				sum = value.Sum(sum, terms[i])
				sum.Label = fmt.Sprintf("n2s%d", i)
			}
		}

		bias := n2.Bias()
		bias.Label = "bn2"
		r := value.Tanh(value.Sum(sum, bias))
		return r
	}

	l1 := nn.NewLayer(nn.LayerCfg{
		Neurons: []*nn.Neuron{n1, n2},
	})

	nh1 := nn.NewNeuron(nn.NeuronCfg{
		Bias:   0.0,
		Params: []*value.Value{value.NewValue(randFloat(-0.5, 0.5), "nhw"), value.NewValue(randFloat(-0.5, 0.5), "nhw")},
	})

	nh1.Forward = func(input []*value.Value) *value.Value {
		params := nh1.Params()
		bias := nh1.Bias()
		bias.Label = "bnh1"

		var terms []*value.Value
		for i := range input {
			n2vi := value.Mul(input[i], params[i])
			terms = append(terms, n2vi)
		}

		var sum *value.Value
		for i := range terms {
			if sum == nil {
				sum = terms[i]
			} else {
				sum = value.Sum(sum, terms[i])
				sum.Label = fmt.Sprintf("n2s%d", i)
			}
		}

		r := value.Sigmoid(value.Sum(sum, bias))
		return r
	}

	l2 := nn.NewLayer(nn.LayerCfg{
		Neurons: []*nn.Neuron{nh1},
	})

	mlp := nn.NewMLP(nn.MLPCfg{
		Layers: []*nn.Layer{l1, l2},
	})

	r := mlp.Inference([]float64{1, 1})

	L := value.Sub(value.NewValue(0, "expected"), r[0])
	L.Label = "L"
	L.Grad = 1

	i := 0
	for i < 5000 {
		x := i % 4
		r := mlp.Inference([]float64{trainingSet[x][0], trainingSet[x][1]})

		L := value.Sub(r[0], value.NewValue(trainingSet[x][2], "expected"))
		L2 := value.Mul(L, L)
		fmt.Printf("Expected: %f, Got: %f \n", trainingSet[x][2], r[0].Data)
		L.Label = "L"
		L2.Grad = 1
		var stack []*value.Value
		visited := make(map[*value.Value]bool)

		var topoSort func(node *value.Value)
		topoSort = func(node *value.Value) {
			current := node
			for !visited[current] {
				visited[current] = true

				for _, parent := range current.Parents {
					if !visited[parent] {
						topoSort(parent)
					}
				}

				stack = append(stack, current)
			}
		}

		topoSort(L2)

		for _, val := range slices.Backward(stack) {
			val.Backprop()
		}
		mlp.UpdateWeights()

		for _, val := range slices.Backward(stack) {
			val.Grad = 0
		}
		i++
	}

	finalTest := [4][2]float64{
		{0, 1},
		{1, 1},
		{1, 0},
		{0, 0},
	}

	for _, t := range finalTest {
		r := mlp.Inference([]float64{t[0], t[1]})
		fmt.Printf("[%f, %f] -> %f \n", t[0], t[1], r[0].Data)
	}
}
