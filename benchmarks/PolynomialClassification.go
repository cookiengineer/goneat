package benchmarks

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"

// PolynomialClassification is a 2D point classification task. A point (x, y)
// in [-1, 1]^2 is labeled positive when it lies on or above the curve
// y = p(x), where p is a polynomial with an odd leading term (x^3, x^5, ...).
//
// The decision boundary is curved, so it cannot be represented by a single
// linear unit. Solving it requires growing hidden neurons and, in practice,
// exploiting several per-node activation functions (the odd/even powers behave
// differently), which is exactly what this task is meant to demonstrate.
type PolynomialClassification struct {
	name         string
	coefficients []float64 // coefficients[i] * x^i
	points       []Sample
}

// NewPolynomialClassification creates the task for the given boundary
// polynomial and grid resolution. Coefficients are ordered from x^0 upward.
func NewPolynomialClassification(name string, coefficients []float64, resolution int) *PolynomialClassification {
	return NewPolynomialClassificationGrid(name, coefficients, resolution, resolution)
}

// NewPolynomialClassificationGrid creates the task for an explicit grid shape.
// The x and y sample counts are independent because the higher odd powers
// (x^5, x^7) are nearly indistinguishable on a coarse square grid: a slightly
// denser x axis is enough to separate them without paying for a fine square
// grid everywhere.
func NewPolynomialClassificationGrid(name string, coefficients []float64, x_resolution, y_resolution int) *PolynomialClassification {

	if x_resolution < 3 {
		x_resolution = 3
	}

	if y_resolution < 3 {
		y_resolution = 3
	}

	task := &PolynomialClassification{
		name:         name,
		coefficients: append([]float64(nil), coefficients...),
	}

	step_x := 2.0 / float64(x_resolution-1)
	step_y := 2.0 / float64(y_resolution-1)

	for ix := 0; ix < x_resolution; ix++ {

		x := -1 + float64(ix)*step_x
		boundary := task.Boundary(x)

		for iy := 0; iy < y_resolution; iy++ {

			y := -1 + float64(iy)*step_y
			label := 0.0

			if y >= boundary {
				label = 1
			}

			task.points = append(task.points, Sample{
				Inputs:  []float64{x, y},
				Targets: []float64{label},
			})

		}

	}

	return task

}

// NewCubicBoundary returns the task with boundary y = x^3.
func NewCubicBoundary(resolution int) *PolynomialClassification {
	return NewPolynomialClassification("cubic", []float64{0, 0, 0, 1}, resolution)
}

// NewQuinticBoundary returns the task with boundary y = x^5.
func NewQuinticBoundary(resolution int) *PolynomialClassification {
	return NewPolynomialClassification("quintic", []float64{0, 0, 0, 0, 0, 1}, resolution)
}

// NewSepticBoundary returns the task with boundary y = x^7.
func NewSepticBoundary(resolution int) *PolynomialClassification {
	return NewPolynomialClassification("septic", []float64{0, 0, 0, 0, 0, 0, 0, 1}, resolution)
}

// NewOddPowerBoundary returns the classification task for y = x^power on the
// tuned higher-order grid, where power is an odd exponent >= 3.
func NewOddPowerBoundary(name string, power int) *PolynomialClassification {

	if power < 3 {
		power = 3
	}

	coefficients := make([]float64, power+1)
	coefficients[power] = 1
	return NewPolynomialClassificationGrid(name, coefficients, higherOrderXResolution, higherOrderYResolution)

}

// Boundary evaluates p(x).
func (p *PolynomialClassification) Boundary(x float64) float64 {

	value := 0.0
	power := 1.0

	for _, coefficient := range p.coefficients {

		value += coefficient * power
		power *= x

	}

	return value

}

// Name implements Task.
func (p *PolynomialClassification) Name() string { return p.name }

// InputCount implements Task.
func (p *PolynomialClassification) InputCount() int { return 2 }

// OutputCount implements Task.
func (p *PolynomialClassification) OutputCount() int { return 1 }

// Points returns the labeled dataset.
func (p *PolynomialClassification) Points() []Sample {
	return append([]Sample(nil), p.points...)
}

// Evaluate implements Task.
func (p *PolynomialClassification) Evaluate(genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		mean_squared_error, _, evaluate_err := evaluatePatterns(network, p.points)

		if evaluate_err == nil {
			return 1 / (1 + mean_squared_error), nil
		} else {
			return 0, evaluate_err
		}

	} else {
		return 0, err
	}

}

// Solved implements Task.
func (p *PolynomialClassification) Solved(genome *neat.Genome) bool {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		_, accuracy, evaluate_err := evaluatePatterns(network, p.points)

		if evaluate_err == nil {
			return accuracy == 1
		} else {
			return false
		}

	} else {
		return false
	}

}

// Accuracy returns the classification accuracy of a genome.
func (p *PolynomialClassification) Accuracy(genome *neat.Genome) float64 {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		_, accuracy, evaluate_err := evaluatePatterns(network, p.points)

		if evaluate_err == nil {
			return accuracy
		} else {
			return 0
		}

	} else {
		return 0
	}

}

// Trainer implements Task.
func (p *PolynomialClassification) Trainer() neat.PhaseTrainer {
	return &SupervisedTrainer{
		Optimizer:   func() backprop.Optimizer { return backprop.NewSGD(0.2, 0.9) },
		WeightRange: 10,
		Samples:     p.points,
	}
}

// Describe returns a human-readable boundary description.
func (p *PolynomialClassification) Describe() string {

	terms := ""

	for power := len(p.coefficients) - 1; power >= 0; power-- {

		coefficient := p.coefficients[power]

		if coefficient == 0 {
			continue
		}

		if terms != "" {
			terms += " + "
		}

		terms += fmt.Sprintf("%g*x^%d", coefficient, power)

	}

	return fmt.Sprintf("y >= %s", terms)

}
