package tensor

import (
	"math"
	"testing"
)

func approxEqual(a, b, eps float64) bool {
	return math.Abs(a-b) < eps
}

func TestMul(t *testing.T) {
	// [2,3] @ [3,2] = [2,2]
	a := NewTensor([]int{2, 3}, []float64{
		1, 2, 3,
		4, 5, 6,
	})
	b := NewTensor([]int{3, 2}, []float64{
		7, 8,
		9, 10,
		11, 12,
	})

	r := a.Mul(b)

	if r.Rows() != 2 || r.Cols() != 2 {
		t.Fatalf("expected shape [2,2], got [%d,%d]", r.Rows(), r.Cols())
	}

	// row 0: 1*7+2*9+3*11=58, 1*8+2*10+3*12=64
	// row 1: 4*7+5*9+6*11=139, 4*8+5*10+6*12=154
	expected := []float64{58, 64, 139, 154}
	for i, v := range expected {
		if !approxEqual(r.Data[i], v, 1e-9) {
			t.Errorf("index %d: expected %f, got %f", i, v, r.Data[i])
		}
	}
}

func TestMulIdentity(t *testing.T) {
	a := NewTensor([]int{3, 3}, []float64{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	})
	identity := NewTensor([]int{3, 3}, []float64{
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
	})

	r := a.Mul(identity)

	for i := range a.Data {
		if !approxEqual(r.Data[i], a.Data[i], 1e-9) {
			t.Errorf("index %d: expected %f, got %f", i, a.Data[i], r.Data[i])
		}
	}
}

func TestMulVector(t *testing.T) {
	// [2,3] @ [3,1] = [2,1]
	a := NewTensor([]int{2, 3}, []float64{
		1, 2, 3,
		4, 5, 6,
	})
	b := NewTensor([]int{3, 1}, []float64{2, 3, 4})

	r := a.Mul(b)

	if r.Rows() != 2 || r.Cols() != 1 {
		t.Fatalf("expected shape [2,1], got [%d,%d]", r.Rows(), r.Cols())
	}

	// row 0: 1*2+2*3+3*4=20
	// row 1: 4*2+5*3+6*4=47
	if !approxEqual(r.Get(0, 0), 20, 1e-9) {
		t.Errorf("expected 20, got %f", r.Get(0, 0))
	}
	if !approxEqual(r.Get(1, 0), 47, 1e-9) {
		t.Errorf("expected 47, got %f", r.Get(1, 0))
	}
}

func TestMulPanicsOnShapeMismatch(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic on shape mismatch")
		}
	}()

	a := NewTensor([]int{2, 3}, make([]float64, 6))
	b := NewTensor([]int{2, 3}, make([]float64, 6))
	a.Mul(b)
}
