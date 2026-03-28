package value

import (
	"autograd/internal/tensor"
	"fmt"
	"math"
)

type Value struct {
	Data      tensor.Tensor
	Grad      tensor.Tensor
	Label     string
	Operation string
	Backprop  func()
	Parents   []*Value
}

func NewValue(data tensor.Tensor, label string) *Value {
	return &Value{
		Data:     data,
		Grad:     tensor.NewTensor(data.Shape, make([]float64, data.Shape[0]*data.Shape[1])),
		Label:    label,
		Backprop: func() {},
	}
}

func Mul(a, b *Value) *Value {
	r := a.Data.Mul(b.Data)
	dcda := tensor.NewTensor(a.Data.Shape, make([]float64, len(a.Data.Data)))
	dcdb := tensor.NewTensor(b.Data.Shape, make([]float64, len(b.Data.Data)))
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, r.Rows()*r.Cols())),
		Parents: []*Value{a, b},
		Label:   fmt.Sprintf("%s @ %s", a.Label, b.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]
		b := out.Parents[1]
		c := out.Grad

		// dc/da = c @ bT
		tensor.Gemm(&dcda, c, b.Data, false, true)
		a.Grad = a.Grad.Add(dcda)

		// dc/db = aT @ c
		tensor.Gemm(&dcdb, a.Data, c, true, false)
		b.Grad = b.Grad.Add(dcdb)
	}

	return out
}

func Add(a, b *Value) *Value {
	r := a.Data.Add(b.Data)
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, r.Rows()*r.Cols())),
		Parents: []*Value{a, b},
		Label:   fmt.Sprintf("%s + %s", a.Label, b.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]
		b := out.Parents[1]

		if a.Grad.Rows() < out.Grad.Rows() {
			a.Grad = a.Grad.Add(out.Grad.SumCols())
		} else {
			a.Grad = a.Grad.Add(out.Grad)
		}

		if b.Grad.Rows() < out.Grad.Rows() {
			b.Grad = b.Grad.Add(out.Grad.SumCols())
		} else {
			b.Grad = b.Grad.Add(out.Grad)
		}
	}

	return out
}

func Sub(a, b *Value) *Value {
	r := a.Data.ApplyBinary(&b.Data, func(x, y float64) float64 { return x - y })
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a, b},
	}

	// 	// x = a - b
	// 	// dL/dx = x.Grad
	// 	// dx/da = 1
	//  // dx/db = -1
	out.Backprop = func() {
		a := out.Parents[0]
		b := out.Parents[1]

		a1 := out.Grad
		a.Grad = a.Grad.Add(a1)

		b1 := out.Grad.Apply(func(x float64) float64 { return -x })
		b.Grad = b.Grad.Add(b1)
	}

	return out
}

func Div(a *Value, c float64) *Value {
	r := a.Data.Apply(func(x float64) float64 { return x / c })
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("%s /", a.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]
		for i := range len(a.Grad.Data) {
			a.Grad.Data[i] += out.Grad.Data[i] * (1 / c)
		}
	}

	return out
}

func Transpose(a *Value) *Value {
	r := a.Data.Transpose()
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("transpose(%s)", a.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]
		for i := range out.Data.Rows() {
			for j := range out.Data.Cols() {
				a.Grad.Set(j, i, a.Grad.Get(j, i)+out.Grad.Get(i, j))
			}
		}
	}

	return out
}

func Tanh(a *Value) *Value {
	r := a.Data.Apply(math.Tanh)
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("tanh(%s)", a.Label),
	}

	// 	// x = tanh(a)
	// 	// dL/dx = x.Grad
	// 	// dx/da = 1 - tanh(x)^2
	// 	x.Backprop = func() {
	// 		a := x.Parents[0]
	// 		a.Grad += (1 - (x.Data * x.Data)) * x.Grad
	out.Backprop = func() {
		a := out.Parents[0]
		a1 := out.Data.Apply(func(x float64) float64 {
			return 1 - (x * x)
		})

		a.Grad = a.Grad.Add(a1.ApplyBinary(&out.Grad, func(x, y float64) float64 { return x * y }))
	}

	return out
}

func Sigmoid(a *Value) *Value {
	r := a.Data.Apply(func(x float64) float64 { return 1 / (1 + math.Exp(-x)) })
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("sigmoid(%s)", a.Label),
	}

	// 	x.Backprop = func() {
	// 		a := x.Parents[0]
	// 		a.Grad += (x.Data * (1 - x.Data)) * x.Grad
	out.Backprop = func() {
		a := out.Parents[0]
		a1 := out.Data.Apply(func(x float64) float64 {
			return x * (1 - x)
		})

		a.Grad = a.Grad.Add(a1.ApplyBinary(&out.Grad, func(x, y float64) float64 { return x * y }))
	}

	return out
}

func Pow2(a *Value) *Value {
	r := a.Data.Apply(func(x float64) float64 { return x * x })
	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("pow2(%s)", a.Label),
	}

	// 	x.Backprop = func() {
	// 		a := x.Parents[0]
	// 		a.Grad += (x.Data * (1 - x.Data)) * x.Grad
	out.Backprop = func() {
		a := out.Parents[0]
		a1 := a.Data.Apply(func(x float64) float64 {
			return 2 * x
		})

		a.Grad = a.Grad.Add(a1.ApplyBinary(&out.Grad, func(x, y float64) float64 { return x * y }))
	}

	return out
}

func LayerNorm(a *Value, gamma *Value, beta *Value) *Value {
	mean := a.Data.SumRows()
	mean.ApplyInPlace(func(x float64) float64 { return x / float64(a.Data.Cols()) })

	variance := make([]float64, a.Data.Rows())
	for i := range a.Data.Rows() {
		sum := 0.0
		rowIdx := a.Data.Cols() * i
		row := a.Data.Data[rowIdx : rowIdx+a.Data.Cols()]
		for j := range a.Data.Cols() {
			diff := row[j] - mean.Get(i, 0)
			sum += diff * diff
		}

		variance[i] = sum / float64(a.Data.Cols())
	}
	xHat := tensor.NewTensor(a.Data.Shape, make([]float64, len(a.Data.Data)))
	std := make([]float64, len(variance))
	for i := range a.Data.Rows() {
		std[i] = math.Sqrt(variance[i] + 1e-5)
	}

	for i := range a.Data.Rows() {
		for j := range a.Data.Cols() {
			xHat.Set(i, j, (a.Data.Get(i, j)-mean.Get(i, 0))/std[i])
		}
	}

	x := xHat.MulElementwise(gamma.Data)
	y := x.Add(beta.Data)

	out := &Value{
		Data:    y,
		Grad:    tensor.NewTensor(y.Shape, make([]float64, len(y.Data))),
		Parents: []*Value{a, gamma, beta},
		Label:   fmt.Sprintf("LayerNorm(%s)", a.Label),
	}

	out.Backprop = func() {
		N := a.Data.Rows()
		D := a.Data.Cols()
		Df := float64(D)

		// dL/dgamma = sum_i(dL/dout[i,j] * xhat[i,j]) — summed across rows
		dxxhat := out.Grad.MulElementwise(xHat)
		dgamma := dxxhat.SumCols()
		gamma.Grad = gamma.Grad.Add(dgamma)

		// dL/dbeta = sum_i(dL/dout[i,j]) — summed across rows
		beta.Grad = beta.Grad.Add(out.Grad.SumCols())

		// dxhat = dL/dout * gamma (element-wise)
		dxhat := out.Grad.MulElementwise(gamma.Data)

		// Per-row sums needed for fused dx
		sumDxhat := make([]float64, N)
		sumDxhatXhat := make([]float64, N)
		for i := range N {
			for j := range D {
				sumDxhat[i] += dxhat.Get(i, j)
				sumDxhatXhat[i] += dxhat.Get(i, j) * xHat.Get(i, j)
			}
		}

		// dx[i,j] = (1/std[i] / D) * (D*dxhat[i,j] - sum_dxhat[i] - xhat[i,j]*sum_dxhat_xhat[i])
		for i := range N {
			for j := range D {
				invStd := 1.0 / std[i]
				dx := (invStd / Df) * (Df*dxhat.Get(i, j) - sumDxhat[i] - xHat.Get(i, j)*sumDxhatXhat[i])
				a.Grad.Set(i, j, a.Grad.Get(i, j)+dx)
			}
		}
	}

	return out
}

func Mean(a *Value) *Value {
	r := a.Data.SumCols()

	out := &Value{
		Data:    tensor.NewTensor([]int{1, 1}, []float64{r.Get(0, 0) / float64(a.Data.Rows())}),
		Grad:    tensor.NewTensor([]int{1, 1}, make([]float64, 1)),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("mean(%s)", a.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]

		a.Grad = a.Grad.Add(out.Grad.Apply(func(x float64) float64 { return x / float64(a.Data.Rows()) }))
	}

	return out
}

func ReLU(a *Value) *Value {
	r := a.Data.Apply(func(x float64) float64 { return math.Max(0, x) })

	out := &Value{
		Data:    tensor.NewTensor([]int{a.Data.Rows(), a.Data.Cols()}, r.Data),
		Grad:    tensor.NewTensor([]int{a.Data.Rows(), a.Data.Cols()}, make([]float64, len(a.Data.Data))),
		Parents: []*Value{a},
		Label:   fmt.Sprintf("ReLU(%s)", a.Label),
	}

	out.Backprop = func() {
		a := out.Parents[0]

		localGrad := out.Grad.ApplyBinary(&out.Data, func(x, y float64) float64 {
			if y > 0 {
				return x
			} else {
				return 0
			}
		})

		a.Grad = a.Grad.Add(localGrad)
	}

	return out
}

func EmbeddingLookup(embedding *Value, tokenIDs []int) *Value {
	r := embedding.Data.GetRows(tokenIDs)

	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor([]int{len(tokenIDs), r.Cols()}, make([]float64, len(r.Data))),
		Parents: []*Value{embedding},
	}

	out.Backprop = func() {
		for i, rowIdx := range tokenIDs {
			rowGrad := out.Grad.GetRow(i)
			embedding.Grad.AccomulateRow(rowIdx, rowGrad)
		}
	}

	return out
}

func Softmax(a *Value) *Value {
	rData := make([]float64, len(a.Data.Data))
	r := tensor.NewTensor([]int{a.Data.Rows(), a.Data.Cols()}, rData)

	for i := range a.Data.Rows() {
		row := a.Data.GetRow(i)
		maxRow := -1e9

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

	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor([]int{a.Data.Rows(), a.Data.Cols()}, make([]float64, len(a.Data.Data))),
		Parents: []*Value{a},
	}

	out.Backprop = func() {
		for r := 0; r < out.Data.Rows(); r++ {

			parent := out.Parents[0]
			for j := range parent.Data.Cols() {
				totalError := 0.0
				yj := out.Data.Get(r, j)

				for i := range out.Data.Cols() {
					yi := out.Data.Get(r, i)
					gradI := out.Grad.Get(r, i)
					var local float64

					if i == j {
						local = yi * (1.0 - yi)
					} else {
						local = -yi * yj
					}

					totalError += local * gradI
				}

				parent.Grad.Set(r, j, parent.Grad.Get(r, j)+totalError)
			}
		}
	}

	return out
}

func CrossEntropy(a *Value, targets []int) *Value {
	rData := make([]float64, a.Data.Rows())
	r := tensor.NewTensor([]int{a.Data.Rows(), 1}, rData)

	for i := range a.Data.Rows() {
		row := a.Data.GetRow(i)

		r.Set(i, 0, -math.Log(row.Data[targets[i]]))
	}

	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor([]int{len(targets), 1}, make([]float64, len(targets))),
		Parents: []*Value{a},
	}

	out.Backprop = func() {
		a := out.Parents[0]

		for i := range a.Data.Rows() {
			local := -1 / (a.Data.Get(i, targets[i]) + 1e-15)
			a.Grad.Set(i, targets[i], a.Grad.Get(i, targets[i])+(out.Grad.Get(i, 0)*local))
		}
	}

	return out
}

func CrossEntropyLogits(logits *Value, targets []int) *Value {
	rData := make([]float64, logits.Data.Rows())
	r := tensor.NewTensor([]int{logits.Data.Rows(), 1}, rData)

	for i := range logits.Data.Rows() {
		row := logits.Data.GetRow(i)
		maxRow := -1e9

		for _, v := range row.Data {
			if v > maxRow {
				maxRow = v
			}
		}

		sum := 0.0
		for _, v := range row.Data {
			sum += math.Exp(v - maxRow)
		}

		r.Set(i, 0, -(row.Data[targets[i]]-maxRow)+math.Log(sum))
	}

	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor([]int{len(targets), 1}, make([]float64, len(targets))),
		Parents: []*Value{logits},
	}

	out.Backprop = func() {
		a := out.Parents[0]
		probs := a.Data.RowsSoftmax()

		for i := range a.Data.Rows() {
			rowGrad := out.Grad.Get(i, 0)

			for j := range a.Data.Cols() {
				grad := probs.Get(i, j)
				if j == targets[i] {
					grad -= 1.0
				}

				a.Grad.Set(i, j, a.Grad.Get(i, j)+(rowGrad*grad))
			}
		}
	}

	return out
}

func Concat(a *Value, b *Value) *Value {
	r := tensor.NewTensor([]int{a.Data.Rows(), a.Data.Cols() + b.Data.Cols()}, make([]float64, len(a.Data.Data)+len(b.Data.Data)))
	dstCols := a.Data.Cols() + b.Data.Cols()

	for i := range a.Data.Rows() {
		copy(r.Data[i*dstCols:(i*dstCols)+a.Data.Cols()], a.Data.Data[i*a.Data.Cols():(i*a.Data.Cols())+a.Data.Cols()])
		copy(r.Data[(i*dstCols)+a.Data.Cols():(i*dstCols)+a.Data.Cols()+b.Data.Cols()], b.Data.Data[i*b.Data.Cols():(i*b.Data.Cols())+b.Data.Cols()])
	}

	out := &Value{
		Data:    r,
		Grad:    tensor.NewTensor(r.Shape, make([]float64, len(r.Data))),
		Parents: []*Value{a, b},
	}

	out.Backprop = func() {
		a, b := out.Parents[0], out.Parents[1]

		for i := range out.Grad.Rows() {
			for j := range a.Data.Cols() {
				a.Grad.Data[i*a.Data.Cols()+j] += out.Grad.Data[i*dstCols+j]
			}
			for j := range b.Data.Cols() {
				b.Grad.Data[i*b.Data.Cols()+j] += out.Grad.Data[i*dstCols+a.Data.Cols()+j]
			}
		}
	}

	return out
}
