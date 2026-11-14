package benchmarks

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"

// Multiplexer is the N-multiplexer task: the first addressBits inputs select
// one of the remaining data inputs, and the network must output that bit. The
// 6-multiplexer (2 address bits) and 11-multiplexer (3 address bits) are
// classic NEAT / HyperNEAT benchmarks.
type Multiplexer struct {
	addressBits  int
	dataBits     int
	patterns     []Sample
	evalPatterns []Sample
}

// NewMultiplexer creates an N-multiplexer with the given number of address
// bits.
func NewMultiplexer(address_bits int) *Multiplexer {

	data_bits := 1 << address_bits
	inputs := address_bits + data_bits
	patterns := make([]Sample, 0, data_bits<<data_bits)

	for address := 0; address < data_bits; address++ {

		for data := 0; data < (1 << data_bits); data++ {

			sample := Sample{
				Inputs:  make([]float64, inputs),
				Targets: []float64{float64((data >> address) & 1)},
			}

			for bit := 0; bit < address_bits; bit++ {
				sample.Inputs[bit] = float64((address >> bit) & 1)
			}

			for bit := 0; bit < data_bits; bit++ {
				sample.Inputs[address_bits+bit] = float64((data >> bit) & 1)
			}

			patterns = append(patterns, sample)

		}

	}

	// NOTE: Evaluation is strided for large data spaces so the 11-multiplexer
	// stays affordable; the full set is still used to declare a genome solved.
	eval_patterns := patterns

	if len(patterns) > 256 {

		stride := len(patterns) / 256
		eval_patterns = make([]Sample, 0, 256)

		for i := 0; i < len(patterns); i += stride {
			eval_patterns = append(eval_patterns, patterns[i])
		}

	}

	return &Multiplexer{
		addressBits:  address_bits,
		dataBits:     data_bits,
		patterns:     patterns,
		evalPatterns: eval_patterns,
	}

}

// Name implements Task.
func (m *Multiplexer) Name() string { return fmt.Sprintf("mux%d", m.addressBits+m.dataBits) }

// InputCount implements Task.
func (m *Multiplexer) InputCount() int { return m.addressBits + m.dataBits }

// OutputCount implements Task.
func (m *Multiplexer) OutputCount() int { return 1 }

// Evaluate implements Task.
func (m *Multiplexer) Evaluate(genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		mean_squared_error, _, evaluate_err := evaluatePatterns(network, m.evalPatterns)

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
func (m *Multiplexer) Solved(genome *neat.Genome) bool {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		_, accuracy, evaluate_err := evaluatePatterns(network, m.patterns)

		if evaluate_err == nil {
			return accuracy == 1
		} else {
			return false
		}

	} else {
		return false
	}

}

// Trainer implements Task.
func (m *Multiplexer) Trainer() neat.PhaseTrainer {
	return &SupervisedTrainer{
		Optimizer:   func() backprop.Optimizer { return backprop.NewSGD(0.2, 0.9) },
		WeightRange: 10,
		Samples:     m.evalPatterns,
	}
}
