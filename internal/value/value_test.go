package value

import (
	"autograd/internal/tensor"
	"math"
	"testing"
)

func TestLayerNormNormalizesEachRow(t *testing.T) {
	a := &Value{Data: tensor.NewTensor([]int{2, 3}, []float64{
		1, 2, 3,
		10, 20, 30,
	})}
	gamma := &Value{Data: tensor.NewTensor([]int{1, 3}, []float64{1, 1, 1})}
	beta := &Value{Data: tensor.NewTensor([]int{1, 3}, []float64{0, 0, 0})}

	out := LayerNorm(a, gamma, beta)

	for row := 0; row < out.Data.Rows(); row++ {
		mean := 0.0
		for col := 0; col < out.Data.Cols(); col++ {
			mean += out.Data.Get(row, col)
		}
		mean /= float64(out.Data.Cols())
		if math.Abs(mean) > 1e-6 {
			t.Fatalf("row %d mean = %f, want near 0", row, mean)
		}

		variance := 0.0
		for col := 0; col < out.Data.Cols(); col++ {
			d := out.Data.Get(row, col)
			variance += d * d
		}
		variance /= float64(out.Data.Cols())
		if math.Abs(variance-1.0) > 1e-3 {
			t.Fatalf("row %d variance = %f, want near 1", row, variance)
		}
	}
}

func TestConcatBackpropSplitsGradientToParents(t *testing.T) {
	a := NewValue(tensor.NewTensor([]int{2, 2}, []float64{
		1, 2,
		3, 4,
	}), "a")
	b := NewValue(tensor.NewTensor([]int{2, 3}, []float64{
		5, 6, 7,
		8, 9, 10,
	}), "b")

	out := Concat(a, b)
	out.Grad = tensor.NewTensor([]int{2, 5}, []float64{
		0.1, 0.2, 0.3, 0.4, 0.5,
		0.6, 0.7, 0.8, 0.9, 1.0,
	})

	out.Backprop()

	wantAGrad := []float64{0.1, 0.2, 0.6, 0.7}
	for i, want := range wantAGrad {
		if got := a.Grad.Data[i]; math.Abs(got-want) > 1e-9 {
			t.Fatalf("a.Grad[%d] = %f, want %f", i, got, want)
		}
	}

	wantBGrad := []float64{0.3, 0.4, 0.5, 0.8, 0.9, 1.0}
	for i, want := range wantBGrad {
		if got := b.Grad.Data[i]; math.Abs(got-want) > 1e-9 {
			t.Fatalf("b.Grad[%d] = %f, want %f", i, got, want)
		}
	}
}
