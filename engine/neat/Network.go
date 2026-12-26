package neat

import "errors"

// Network is the phenotype of a genome: a topologically ordered evaluation
// plan. Build one per genome and reuse it across activations; it owns its
// value buffer and performs no allocations during Activate.
type Network struct {
	genome    *Genome
	order     []int
	incoming  map[int][]int
	inputIDs  []int
	outputIDs []int
	biasID    int
	hasBias   bool
	values    map[int]float64
}

// NewNetwork builds and topologically sorts the evaluation plan.
func NewNetwork(genome *Genome) (*Network, error) {

	network := &Network{
		genome:   genome,
		incoming: make(map[int][]int),
		values:   make(map[int]float64, len(genome.Nodes)),
	}
	network.inputIDs = genome.InputIDs()
	network.outputIDs = genome.OutputIDs()
	network.biasID, network.hasBias = genome.BiasID()

	for index, connection := range genome.Connections {
		if connection.Enabled == true {
			network.incoming[connection.Out] = append(network.incoming[connection.Out], index)
		}
	}

	order, err := topologicalOrder(genome)
	if err == nil {

		network.order = order
		return network, nil

	} else {
		return nil, err
	}

}

// Genome returns the underlying genotype.
func (n *Network) Genome() *Genome { return n.genome }

// InputCount returns the number of input nodes.
func (n *Network) InputCount() int { return len(n.inputIDs) }

// OutputCount returns the number of output nodes.
func (n *Network) OutputCount() int { return len(n.outputIDs) }

// InputIDs returns the input node IDs in frame order.
func (n *Network) InputIDs() []int { return n.inputIDs }

// OutputIDs returns the output node IDs in frame order.
func (n *Network) OutputIDs() []int { return n.outputIDs }

// Order returns the evaluation order as node IDs.
func (n *Network) Order() []int { return n.order }

// IncomingIndices returns the indices of enabled connections targeting a node.
// Use Connection to read the gene; weights therefore always reflect the latest
// genome state without rebuilding the network.
func (n *Network) IncomingIndices(id int) []int { return n.incoming[id] }

// Connection returns the connection gene at the given genome index.
func (n *Network) Connection(index int) ConnectionGene {
	return n.genome.Connections[index]
}

// Incoming returns copies of the enabled connections targeting a node.
func (n *Network) Incoming(id int) []ConnectionGene {

	indices := n.incoming[id]
	if len(indices) > 0 {

		connections := make([]ConnectionGene, 0, len(indices))
		for _, index := range indices {
			connections = append(connections, n.genome.Connections[index])
		}
		return connections

	} else {
		return nil
	}

}

// Node returns a node gene by ID.
func (n *Network) Node(id int) NodeGene {

	if node := n.genome.NodeByID(id); node != nil {
		return *node
	} else {
		return NodeGene{ID: id, Type: NodeHidden, Activation: ActivationLinear}
	}

}

// Value returns the last computed activation of a node.
func (n *Network) Value(id int) float64 { return n.values[id] }

// Activate evaluates the network for the given inputs and writes the outputs.
func (n *Network) Activate(inputs []float64, outputs []float64) error {

	if len(inputs) >= len(n.inputIDs) {

		if len(outputs) >= len(n.outputIDs) {

			for id := range n.values {
				n.values[id] = 0
			}
			for index, id := range n.inputIDs {
				n.values[id] = inputs[index]
			}
			if n.hasBias == true {
				n.values[n.biasID] = 1
			}

			for _, id := range n.order {

				node := n.genome.NodeByID(id)
				if node != nil && node.Type != NodeInput && node.Type != NodeBias {

					n.values[id] = n.evaluateNode(*node)
				} else {
					continue
				}

			}

			for index, id := range n.outputIDs {
				outputs[index] = n.values[id]
			}
			return nil

		} else {
			return errors.New("Network.Activate: output buffer too small")
		}
	} else {
		return errors.New("Network.Activate: not enough inputs for network")
	}

}

func (n *Network) evaluateNode(node NodeGene) float64 {

	indices := n.incoming[node.ID]
	if len(indices) > 0 {

		if node.Activation != ActivationMult {

			sum := 0.0
			for _, index := range indices {

				connection := n.genome.Connections[index]
				sum += connection.Weight * n.values[connection.In]

			}
			return node.Activation.Apply(sum)

		} else {

			product := 1.0
			for _, index := range indices {

				connection := n.genome.Connections[index]
				product *= connection.Weight * n.values[connection.In]

			}
			return product

		}

	} else {
		return node.Activation.Apply(0)
	}

}
