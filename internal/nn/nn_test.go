package nn

import (
	"autograd/internal/tensor"
	"autograd/internal/value"
	"math"
	"testing"
)

func TestUpdateWeightsUsesGlobalL2Clipping(t *testing.T) {
	p1 := &value.Value{
		Data: tensor.NewTensor([]int{1, 2}, []float64{10, 10}),
		Grad: tensor.NewTensor([]int{1, 2}, []float64{30, 40}),
	}
	p2 := &value.Value{
		Data: tensor.NewTensor([]int{1, 1}, []float64{5}),
		Grad: tensor.NewTensor([]int{1, 1}, []float64{120}),
	}

	mlp := NewMLP(MLPCfg{Parameters: []*value.Value{p1, p2}})
	mlp.UpdateWeights(1.0)

	globalNorm := math.Sqrt(30*30 + 40*40 + 120*120)
	scale := 100.0 / globalNorm

	want1 := []float64{10 - 30*scale, 10 - 40*scale}
	want2 := 5 - 120*scale

	for i, want := range want1 {
		got := p1.Data.Data[i]
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("p1[%d]: got %f want %f", i, got, want)
		}
	}

	if got := p2.Data.Data[0]; math.Abs(got-want2) > 1e-9 {
		t.Fatalf("p2: got %f want %f", got, want2)
	}
}
