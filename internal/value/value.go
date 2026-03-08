package value

import (
	"fmt"
	"math"
)

type Value struct {
	Data      float64
	Grad      float64
	Label     string
	Operation string
	Backprop  func()
	Parents   []*Value
}

func NewValue(data float64, label string) *Value {
	return &Value{
		Data:     data,
		Grad:     0,
		Label:    label,
		Backprop: func() {},
	}
}

func Sum(a, b *Value) *Value {

	x := Value{
		Data:      a.Data + b.Data,
		Grad:      0,
		Operation: "+",
		Parents:   []*Value{a, b},
	}
	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)

	// x = a + b
	// dL/dx = x.Grad
	// dx/da = 1
	// dx/db = 1
	x.Backprop = func() {
		a := x.Parents[0]
		b := x.Parents[1]
		a.Grad += x.Grad
		b.Grad += x.Grad

	}

	return &x
}

func Sub(a, b *Value) *Value {

	x := Value{
		Data:      a.Data - b.Data,
		Grad:      0,
		Operation: "-",
		Parents:   []*Value{a, b},
	}
	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)

	// x = a - b
	// dL/dx = x.Grad
	// dx/da = 1
	// dx/db = -1
	x.Backprop = func() {
		a := x.Parents[0]
		b := x.Parents[1]
		a.Grad += x.Grad
		b.Grad -= x.Grad

	}

	return &x
}

func Mul(a, b *Value) *Value {
	x := Value{
		Data:      a.Data * b.Data,
		Grad:      0,
		Operation: "*",
		Parents:   []*Value{a, b},
	}
	x.Label = fmt.Sprintf("%s%s", a.Label, b.Label)

	// x = a * b
	// dL/dx = x.Grad
	// dx/da = 1 * b
	// dx/db = 1 * a
	x.Backprop = func() {
		a := x.Parents[0]
		b := x.Parents[1]
		a.Grad += x.Grad * b.Data
		b.Grad += x.Grad * a.Data

	}

	return &x
}

func Div(a, b *Value) *Value {
	x := Value{
		Data:      a.Data / b.Data,
		Grad:      0,
		Operation: "/",
		Parents:   []*Value{a, b},
	}

	// x = a / b
	// dL/dx = x.Grad
	// dx/da = 1/b
	// dx/db = -a / b^2
	x.Backprop = func() {
		a := x.Parents[0]
		b := x.Parents[1]
		a.Grad += (1 / b.Data) * x.Grad
		b.Grad += (-a.Data * (1 / (b.Data * b.Data))) * x.Grad

	}

	return &x

}

func Tanh(a *Value) *Value {
	x := Value{
		Data:      math.Tanh(a.Data),
		Grad:      0,
		Operation: "tanh",
		Parents:   []*Value{a},
	}
	x.Label = fmt.Sprintf("tanh(%s)", a.Label)

	// x = tanh(a)
	// dL/dx = x.Grad
	// dx/da = 1 - tanh(x)^2
	x.Backprop = func() {
		a := x.Parents[0]
		a.Grad += (1 - (x.Data * x.Data)) * x.Grad

	}

	return &x

}

func Sigmoid(a *Value) *Value {
	x := Value{
		Data:      1 / (1 + math.Exp(-a.Data)),
		Grad:      0,
		Operation: "sigmoid",
		Parents:   []*Value{a},
	}
	x.Label = fmt.Sprintf("sigmoid(%s)", a.Label)

	// x = sigmoid(a)
	// dL/dx = x.Grad
	// dx/da = x.Data x (1 - x.Data)
	x.Backprop = func() {
		a := x.Parents[0]
		a.Grad += (x.Data * (1 - x.Data)) * x.Grad
	}

	return &x
}
