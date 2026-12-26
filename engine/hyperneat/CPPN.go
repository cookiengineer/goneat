package hyperneat

import "github.com/cookiengineer/goneat/engine/neat"
import "errors"

// CPPN is a Compositional Pattern Producing Network: a neat network that maps
// substrate coordinates to connection weights (and optionally a link
// expression output).
type CPPN struct {
	genome     *neat.Genome
	network    *neat.Network
	inputCount int
	inputs     []float64
	outputs    []float64
}

// NewCPPN builds a CPPN around a genome. The genome must have 4 inputs (2D),
// 6 inputs (3D), and at least one output.
func NewCPPN(genome *neat.Genome) (*CPPN, error) {

	if genome != nil {

		network, err := neat.NewNetwork(genome)
		if err == nil {

			input_count := network.InputCount()
			if input_count == CPPNInputs || input_count == CPPNInputs2D {

				if network.OutputCount() >= 1 {

					return &CPPN{
						genome:     genome,
						network:    network,
						inputCount: input_count,
						inputs:     make([]float64, input_count),
						outputs:    make([]float64, network.OutputCount()),
					}, nil

				} else {
					return nil, errors.New("hyperneat.NewCPPN: cppn must have at least one output")
				}

			} else {
				return nil, errors.New("hyperneat.NewCPPN: cppn must have 4 or 6 inputs")
			}

		} else {
			return nil, err
		}

	} else {
		return nil, errors.New("hyperneat.NewCPPN: nil cppn genome")
	}

}

// Genome returns the underlying CPPN genome.
func (c *CPPN) Genome() *neat.Genome { return c.genome }

// OutputCount returns the number of CPPN outputs.
func (c *CPPN) OutputCount() int { return c.network.OutputCount() }

// InputCount returns the number of CPPN coordinate inputs (4 or 6).
func (c *CPPN) InputCount() int { return c.inputCount }

func (c *CPPN) coordinateValues(source, target Point) []float64 {

	if c.inputCount != CPPNInputs2D {

		return []float64{source.X, source.Y, source.Z, target.X, target.Y, target.Z}
	} else {
		return []float64{source.X, source.Y, target.X, target.Y}
	}

}

// Query evaluates the CPPN for source and target coordinates. The returned
// slice is owned by the CPPN and is valid until the next Query.
func (c *CPPN) Query(source, target Point) ([]float64, error) {

	values := c.coordinateValues(source, target)
	copy(c.inputs, values)
	if err := c.network.Activate(c.inputs, c.outputs); err == nil {
		return c.outputs, nil
	} else {
		return nil, err
	}

}
