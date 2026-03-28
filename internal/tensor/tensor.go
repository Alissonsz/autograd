package tensor

import (
	"fmt"
	"math"
	"math/rand/v2"

	"gonum.org/v1/gonum/mat"
)

func randFloat(min, max float64) float64 {
	return min + (max-min)*rand.Float64()
}

type Tensor struct {
	Shape []int
	Data  []float64
}

func TopMasked(shape []int) Tensor {
	t := make([]float64, shape[0]*shape[1])
	data := NewTensor(shape, t)
	for i := range shape[0] {
		for j := range shape[1] {
			if j > i {
				data.Set(i, j, -1e9)
			}
		}
	}

	return data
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

func (t *Tensor) MaskTop() {
	for i := range t.Shape[0] {
		for j := range t.Shape[1] {
			if j > i {
				t.Set(i, j, -1e9)
			}
		}
	}
}

func (t *Tensor) Set(row, col int, val float64) {
	t.Data[(row*t.Cols())+col] = val
}

func (t *Tensor) Acc(row, col int, val float64) {
	t.Data[(row*t.Cols())+col] += val
}

func (t *Tensor) Get(row, col int) float64 {
	i := (row * (t.Cols())) + col
	return t.Data[i]
}

func (t *Tensor) GetRow(row int) Tensor {
	rowIdx := row * (t.Cols())
	return NewTensor([]int{1, t.Cols()}, t.Data[rowIdx:rowIdx+t.Cols()])
}

func (t *Tensor) GetRows(rows []int) Tensor {
	batchSize := len(rows)

	newData := make([]float64, batchSize*t.Cols())
	for i, row := range rows {
		startIdx := (row * t.Cols())
		endIdx := startIdx + t.Cols()

		copy(newData[int(i*t.Cols()):], t.Data[startIdx:endIdx])
	}

	return NewTensor([]int{batchSize, t.Cols()}, newData)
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

	l := mat.NewDense(a.Rows(), a.Cols(), a.Data)
	r := mat.NewDense(b.Rows(), b.Cols(), b.Data)
	var v mat.Dense
	v.Mul(l, r)

	return Tensor{
		Shape: []int{a.Rows(), b.Cols()},
		Data:  v.RawMatrix().Data,
	}
}

func Gemm(dst *Tensor, a, b Tensor, transA, transB bool) {
	rows := a.Rows()
	cols := b.Cols()
	if transA {
		rows = a.Cols()
	}
	if transB {
		cols = b.Rows()
	}
	need := rows * cols
	if len(dst.Data) != need {
		dst.Data = make([]float64, need)
	}

	dst.Shape = []int{rows, cols}
	ad := mat.NewDense(a.Rows(), a.Cols(), a.Data)
	bd := mat.NewDense(b.Rows(), b.Cols(), b.Data)
	rd := mat.NewDense(rows, cols, dst.Data)

	switch {
	case transA && transB:
		rd.Mul(ad.T(), bd.T())
	case transA:
		rd.Mul(ad.T(), bd)
	case transB:
		rd.Mul(ad, bd.T())
	default:
		rd.Mul(ad, bd)
	}
}

func (a *Tensor) Add(b Tensor) Tensor {
	isSameShape := a.Cols() == b.Cols() && a.Rows() == b.Rows()
	isBColVector := b.Cols() == 1 && b.Rows() == a.Rows()
	isBRowVector := b.Rows() == 1 && b.Cols() == a.Cols()

	if !isSameShape && !isBColVector && !isBRowVector {
		panic(fmt.Sprintf("Cannot add [%d, %d] and [%d, %d] \n", a.Rows(), a.Cols(), b.Rows(), b.Cols()))
	}

	if isSameShape {
		for i := range a.Rows() {
			for j := range b.Cols() {
				a.Set(i, j, a.Get(i, j)+b.Get(i, j))
			}
		}

		return *a
	}

	if isBColVector {
		for i := range a.Rows() {
			for j := range a.Cols() {
				a.Set(i, j, a.Get(i, j)+b.Get(i, 0))
			}
		}

		return *a
	}

	if isBRowVector {
		for i := range a.Rows() {
			for j := range a.Cols() {
				a.Set(i, j, a.Get(i, j)+b.Get(0, j))
			}
		}

		return *a
	}

	panic("Cannot add matrices")
}

func (a *Tensor) MulElementwise(b Tensor) Tensor {
	isSameShape := a.Cols() == b.Cols() && a.Rows() == b.Rows()
	isBColVector := b.Cols() == 1 && b.Rows() == a.Rows()
	isBRowVector := b.Rows() == 1 && b.Cols() == a.Cols()

	if !isSameShape && !isBColVector && !isBRowVector {
		panic(fmt.Sprintf("Cannot multiply [%d, %d] and [%d, %d] \n", a.Rows(), a.Cols(), b.Rows(), b.Cols()))
	}

	r := NewTensor([]int{a.Rows(), a.Cols()}, make([]float64, a.Rows()*a.Cols()))
	if isSameShape {
		for i := range a.Rows() {
			for j := range a.Cols() {
				r.Set(i, j, a.Get(i, j)*b.Get(i, j))
			}
		}
		return r
	}

	if isBColVector {
		for i := range a.Rows() {
			for j := range a.Cols() {
				r.Set(i, j, a.Get(i, j)*b.Get(i, 0))
			}
		}
		return r
	}

	for i := range a.Rows() {
		for j := range a.Cols() {
			r.Set(i, j, a.Get(i, j)*b.Get(0, j))
		}
	}

	return r
}

func (t *Tensor) RowsSoftmax() Tensor {
	r := NewTensor(t.Shape, make([]float64, len(t.Data)))

	for i := range t.Rows() {
		row := t.GetRow(i)
		maxRow := math.Inf(-1)

		for _, x := range row.Data {
			if x > maxRow {
				maxRow = x
			}
		}

		sum := float64(0)
		for _, x := range row.Data {
			sum += math.Exp(x - maxRow)
		}

		for j, x := range row.Data {
			r.Set(i, j, math.Exp(x-maxRow)/sum)
		}
	}

	return r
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

func (a *Tensor) ApplyInPlace(f func(float64) float64) {
	for i := range a.Data {
		a.Data[i] = f(a.Data[i])
	}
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

func (a *Tensor) ApplyBinaryInPlace(b *Tensor, f func(x, y float64) float64) {
	for i := range a.Data {
		a.Data[i] = f(a.Data[i], b.Data[i])
	}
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
	r := make([]float64, a.Rows())

	for i := range a.Rows() {
		for j := range a.Cols() {
			r[i] += a.Get(i, j)
		}
	}

	return Tensor{
		Shape: []int{a.Rows(), 1},
		Data:  r,
	}
}

func (a *Tensor) SumCols() Tensor {
	r := make([]float64, a.Cols())

	for i := range a.Cols() {
		for j := range a.Rows() {
			r[i] += a.Get(j, i)
		}
	}

	return Tensor{
		Shape: []int{1, a.Cols()},
		Data:  r,
	}
}

func (t *Tensor) AccomulateRow(row int, data Tensor) {
	rowIdx := row * t.Cols()

	for i := range t.Cols() {
		t.Data[rowIdx+i] += data.Data[i]
	}
}

func (a *Tensor) Fill(v float64) {
	for i := range len(a.Data) {
		a.Data[i] = v
	}
}

func (t *Tensor) Sample() int {
	r := randFloat(0, 1)
	acc := 0.0
	for i, v := range t.Data {
		acc += v
		if acc >= r {
			return i
		}
	}

	return 0
}

func (a *Tensor) FillRand(min, max float64) {
	for i := range len(a.Data) {
		a.Data[i] = randFloat(min, max)
	}
}

func (a *Tensor) AbsSum() float64 {
	sum := 0.0
	for i := range len(a.Data) {
		sum += math.Abs(a.Data[i])
	}

	return sum
}
