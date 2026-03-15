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
		dcda := c.Mul(b.Data.Transpose())
		a.Grad = a.Grad.Add(dcda)

		// dc/db = aT @ c
		aT := Value{
			Data: a.Data.Transpose(),
		}
		dcdb := aT.Data.Mul(c)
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

		a.Data.Print()
		b.Data.Print()

		out.Grad.Print()

		if a.Grad.Rows() < out.Grad.Rows() {
			a.Grad = a.Grad.Add(out.Grad.SumRows())
		} else {
			a.Grad = a.Grad.Add(out.Grad)
		}

		if b.Grad.Rows() < out.Grad.Rows() {
			b.Grad = b.Grad.Add(out.Grad.SumRows())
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

func Mean(a *Value) *Value {
	r := a.Data.SumRows()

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

// func Sum(a, b *Value) *Value {
// 	x := Value{
// 		Data:      a.Data + b.Data,
// 		Grad:      0,
// 		Operation: "+",
// 		Parents:   []*Value{a, b},
// 	}
// 	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)
//
// 	// x = a + b
// 	// dL/dx = x.Grad
// 	// dx/da = 1
// 	// dx/db = 1
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		b := x.Parents[1]
// 		a.Grad += x.Grad
// 		b.Grad += x.Grad
//
// 	}
//
// 	return &x
// }
//
// func Sub(a, b *Value) *Value {
//
// 	x := Value{
// 		Data:      a.Data - b.Data,
// 		Grad:      0,
// 		Operation: "-",
// 		Parents:   []*Value{a, b},
// 	}
// 	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)
//
// 	// x = a - b
// 	// dL/dx = x.Grad
// 	// dx/da = 1
// 	// dx/db = -1
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		b := x.Parents[1]
// 		a.Grad += x.Grad
// 		b.Grad -= x.Grad
//
// 	}
//
// 	return &x
// }
//
// func Mul(a, b *Value) *Value {
// 	x := Value{
// 		Data:      a.Data * b.Data,
// 		Grad:      0,
// 		Operation: "*",
// 		Parents:   []*Value{a, b},
// 	}
// 	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)
//
// 	// x = a * b
// 	// dL/dx = x.Grad
// 	// dx/da = 1 * b
// 	// dx/db = 1 * a
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		b := x.Parents[1]
// 		a.Grad += x.Grad * b.Data
// 		b.Grad += x.Grad * a.Data
//
// 	}
//
// 	return &x
// }
//
// func Div(a, b *Value) *Value {
// 	x := Value{
// 		Data:      a.Data / b.Data,
// 		Grad:      0,
// 		Operation: "/",
// 		Parents:   []*Value{a, b},
// 	}
//
// 	// x = a / b
// 	// dL/dx = x.Grad
// 	// dx/da = 1/b
// 	// dx/db = -a / b^2
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		b := x.Parents[1]
// 		a.Grad += (1 / b.Data) * x.Grad
// 		b.Grad += (-a.Data * (1 / (b.Data * b.Data))) * x.Grad
//
// 	}
//
// 	return &x
//
// }
//
// func Tanh(a *Value) *Value {
// 	x := Value{
// 		Data:      math.Tanh(a.Data),
// 		Grad:      0,
// 		Operation: "tanh",
// 		Parents:   []*Value{a},
// 	}
// 	x.Label = fmt.Sprintf("tanh(%s)", a.Label)
//
// 	// x = tanh(a)
// 	// dL/dx = x.Grad
// 	// dx/da = 1 - tanh(x)^2
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		a.Grad += (1 - (x.Data * x.Data)) * x.Grad
//
// 	}
//
// 	return &x
//
// }
//
// func Sigmoid(a *Value) *Value {
// 	x := Value{
// 		Data:      1 / (1 + math.Exp(-a.Data)),
// 		Grad:      0,
// 		Operation: "sigmoid",
// 		Parents:   []*Value{a},
// 	}
// 	x.Label = fmt.Sprintf("sigmoid(%s)", a.Label)
//
// 	// x = sigmoid(a)
// 	// dL/dx = x.Grad
// 	// dx/da = x.Data x (1 - x.Data)
// 	x.Backprop = func() {
// 		a := x.Parents[0]
// 		a.Grad += (x.Data * (1 - x.Data)) * x.Grad
// 	}
//
// 	return &x
// }
