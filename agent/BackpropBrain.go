package agent

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "fmt"

// BackpropBrain is a fixed-topology feed-forward network trained purely by
// gradient descent. It does not participate in NEAT mutation; it exists for
// tasks where the topology is known and only the weights need to be learned.
//
// Internally it reuses NEATBrain over a constructed genome, so gradient
// learning, cloning and snapshots behave identically.
type BackpropBrain struct {
	*NEATBrain
}

// NewBackpropBrain builds a single-hidden-layer network with the given
// dimensions. A hidden count of zero produces a direct input-to-output map.
func NewBackpropBrain(
	input_dimensions, output_dimensions, hidden_dimensions int,
	hidden_activation neat.ActivationType,
	optimizer backprop.Optimizer,
	weight_range float64,
	rng *random.Rand,
) (*BackpropBrain, error) {

	if input_dimensions > 0 && output_dimensions > 0 {

		if hidden_dimensions >= 0 {

			if optimizer == nil {
				optimizer = backprop.NewSGD(0.1, 0.9)
			}

			if rng == nil {
				rng = random.New(1)
			}

			tracker := neat.NewInnovationTracker(input_dimensions, output_dimensions)
			genome := &neat.Genome{ID: -1}

			for input := 0; input < input_dimensions; input++ {
				genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: input, Type: neat.NodeInput, Activation: neat.ActivationLinear})
			}

			bias_id := input_dimensions
			genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: bias_id, Type: neat.NodeBias, Activation: neat.ActivationLinear})

			hidden_ids := make([]int, 0, hidden_dimensions)
			for hidden := 0; hidden < hidden_dimensions; hidden++ {

				id := tracker.NextNodeID()
				hidden_ids = append(hidden_ids, id)
				genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: id, Type: neat.NodeHidden, Activation: hidden_activation})

			}

			output_ids := make([]int, 0, output_dimensions)
			for output := 0; output < output_dimensions; output++ {

				id := input_dimensions + 1 + output
				output_ids = append(output_ids, id)
				genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: id, Type: neat.NodeOutput, Activation: neat.ActivationSigmoid})

			}

			add_connection := func(source_id, target_id int) {
				genome.Connections = append(genome.Connections, neat.ConnectionGene{
					Innovation: tracker.ConnectionInnovation(source_id, target_id),
					In:         source_id,
					Out:        target_id,
					Weight:     rng.NormFloat64(),
					Enabled:    true,
				})
			}

			if len(hidden_ids) == 0 {
				for source := 0; source <= input_dimensions; source++ {
					for _, output_id := range output_ids {
						add_connection(source, output_id)
					}
				}
			} else {

				for source := 0; source <= input_dimensions; source++ {
					for _, hidden_id := range hidden_ids {
						add_connection(source, hidden_id)
					}
				}

				for _, hidden_id := range hidden_ids {
					for _, output_id := range output_ids {
						add_connection(hidden_id, output_id)
					}
				}

				for _, output_id := range output_ids {
					add_connection(bias_id, output_id)
				}

			}

			brain, err := NewNEATBrainWithTrainer(genome, backprop.NewTrainer(optimizer, weight_range), backprop.MSELoss{})
			if err == nil {
				return &BackpropBrain{NEATBrain: brain}, nil
			} else {
				return nil, err
			}

		} else {
			return nil, fmt.Errorf("agent.NewBackpropBrain: Hidden dimensions must be non-negative")
		}
	} else {
		return nil, fmt.Errorf("agent.NewBackpropBrain: Invalid backprop dimensions (%d -> %d)", input_dimensions, output_dimensions)
	}

}
