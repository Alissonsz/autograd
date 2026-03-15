package main

import (
	"autograd/internal/nn"
	"autograd/internal/tensor"
	"autograd/internal/value"
	"fmt"
	"slices"
)

var trainingSet = []float64{
	1, 0,
	0, 0,
	1, 1,
	0, 1,
}

var expected = []float64{1, 0, 0, 1}

func main() {
	l1Tensor := tensor.NewHeTensor(2, 4)
	l1v := value.NewValue(l1Tensor, "l1")

	lv2Tensor := tensor.NewHeTensor(4, 1)
	l2v := value.NewValue(lv2Tensor, "l2")

	l1 := nn.NewLayer(l1v, 4)
	l1.Forward = func(input *value.Value) *value.Value {
		fmt.Println("Forwarding l1")
		c := value.Mul(input, l1.Weights)
		o := value.Add(c, l1.Bias)
		r := value.ReLU(o)

		return r
	}

	l2 := nn.NewLayer(l2v, 1)
	l2.Forward = func(input *value.Value) *value.Value {
		fmt.Println("Forwaring l2")
		c := value.Mul(input, l2.Weights)
		r := value.Sigmoid(value.Add(c, l2.Bias))
		return r
	}

	mlp := nn.NewMLP(nn.MLPCfg{
		Layers: []*nn.Layer{l1, l2},
	})

	for range 1000 {
		input := value.NewValue(tensor.NewTensor([]int{4, 2}, trainingSet), "input")
		input.Backprop = func() {}
		r := mlp.Inference(input)
		r.Label = "Inference r"
		l := value.Sub(value.NewValue(tensor.Tensor{Data: expected, Shape: []int{4, 1}}, "l"), r)
		l2 := value.Pow2(l)
		l.Label = "l2"

		lAll := value.Mean(l2)
		lAll.Grad.Data = []float64{1.0}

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

		topoSort(lAll)

		for _, val := range slices.Backward(stack) {
			if val.Backprop != nil {
				val.Backprop()
			} else {
				fmt.Printf("No backprop fn for: %s \n", val.Label)
			}
		}

		mlp.UpdateWeights()
		for _, val := range slices.Backward(stack) {
			val.Grad.Data = make([]float64, len(val.Grad.Data))
		}

		fmt.Printf("want: %#v, got: %#v \n", expected, r.Data)
	}
}
