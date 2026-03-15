package tensor

import (
	"fmt"
	"math"
	"math/rand/v2"
)

func randFloat(min, max float64) float64 {
	return min + (max-min)*rand.Float64()
}

type Tensor struct {
	Shape []int
	Data  []float64
}

func NewTensor(shape []int, data []float64) Tensor {
	return Tensor{
		Shape: shape,
		Data:  data,
	}
}

func NewHeTensor(n_in, n_out int) Tensor {
	sigma := math.Sqrt(2.0 / float64(n_in))

	data := make([]float64, n_in*n_out)
	for i := range data {
		data[i] = randFloat(-1.0, 1.0) * sigma
	}

	return NewTensor([]int{n_in, n_out}, data)
}

func (t *Tensor) Set(row, col int, val float64) {
	t.Data[(row*t.Cols())+col] = val
}

func (t *Tensor) Get(row, col int) float64 {
	i := (row * (t.Cols())) + col
	return t.Data[i]
}

func (t *Tensor) Cols() int {
	return t.Shape[1]
}

func (t *Tensor) Rows() int {
	return t.Shape[0]
}

/*
1 2 3
4 2 6

# X

2 1
3 2
5 1
*/

func (a *Tensor) Mul(b Tensor) Tensor {
	if a.Cols() != b.Rows() {
		panic(fmt.Sprintf("Cant multiply those tensors: [%d, %d] @ [%d, %d]", a.Rows(), a.Cols(), b.Rows(), b.Cols()))
	}

	i := 0
	v := NewTensor([]int{a.Rows(), b.Cols()}, make([]float64, a.Rows()*b.Cols()))

	for i < a.Rows() {
		j := 0
		for j < b.Cols() {
			sum := float64(0)
			k := 0
			for k < a.Cols() {
				sum += a.Get(i, k) * b.Get(k, j)
				k++
			}
			v.Set(i, j, sum)
			sum = 0
			j++
		}
		i++
	}
	fmt.Println(" = ")
	return v
}

func (a *Tensor) Add(b Tensor) Tensor {
	isSameShape := a.Cols() == b.Cols() && a.Rows() == b.Rows()
	isBColVector := b.Cols() == 1 && b.Rows() == a.Rows()
	isBRowVector := b.Rows() == 1 && b.Cols() == a.Cols()

	if !isSameShape && !isBColVector && !isBRowVector {
		panic(fmt.Sprintf("Cannot add [%d, %d] and [%d, %d] \n", a.Rows(), a.Cols(), b.Rows(), b.Cols()))
	}

	if isSameShape {
		r := NewTensor([]int{a.Rows(), a.Cols()}, make([]float64, a.Rows()*a.Cols()))
		for i := range a.Rows() {
			for j := range b.Cols() {
				r.Set(i, j, a.Get(i, j)+b.Get(i, j))
			}
		}

		return r
	}

	if isBColVector {
		r := NewTensor([]int{a.Rows(), a.Cols()}, make([]float64, a.Rows()*a.Cols()))
		for i := range a.Rows() {
			for j := range a.Cols() {
				r.Set(i, j, a.Get(i, j)+b.Get(i, 0))
			}
		}

		return r
	}

	if isBRowVector {
		r := NewTensor([]int{a.Rows(), a.Cols()}, make([]float64, a.Rows()*a.Cols()))
		for i := range a.Rows() {
			for j := range a.Cols() {
				r.Set(i, j, a.Get(i, j)+b.Get(0, j))
			}
		}

		return r
	}

	panic("Cannot add matrices")
}

func (a *Tensor) Apply(f func(float64) float64) Tensor {
	r := Tensor{
		Shape: a.Shape,
		Data:  make([]float64, a.Rows()*a.Cols()),
	}

	for i := range a.Data {
		r.Data[i] = f(a.Data[i])
	}

	return r
}

func (a *Tensor) ApplyBinary(b *Tensor, f func(x, y float64) float64) Tensor {
	r := Tensor{
		Shape: a.Shape,
		Data:  make([]float64, a.Rows()*a.Cols()),
	}

	for i := range a.Data {
		r.Data[i] = f(a.Data[i], b.Data[i])
	}

	return r
}

func (t *Tensor) Print() {
	fmt.Printf("Tensor[%d, %d]:\n", t.Rows(), t.Cols())
	for i := 0; i < t.Rows(); i++ {
		fmt.Printf("  [ ")
		for j := 0; j < t.Cols(); j++ {
			fmt.Printf("%8.4f ", t.Get(i, j))
		}
		fmt.Printf("]\n")
	}
}

func (a *Tensor) Transpose() Tensor {
	r := Tensor{
		Data:  make([]float64, len(a.Data)),
		Shape: []int{a.Cols(), a.Rows()},
	}

	for i := range a.Rows() {
		for j := range a.Cols() {
			r.Set(j, i, a.Get(i, j))
		}
	}

	return r
}

func (a *Tensor) SumRows() Tensor {
	r := make([]float64, a.Cols())

	for i := range a.Rows() {
		for j := range a.Cols() {
			r[j] += a.Get(i, j)
		}
	}

	return Tensor{
		Shape: []int{1, a.Cols()},
		Data:  r,
	}
}
