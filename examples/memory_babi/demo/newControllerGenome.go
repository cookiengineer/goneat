package memorybabi

import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"

func newControllerGenome(input_count, output_count, hidden_count int, seed int64) *neat.Genome {

	rng := random.New(seed)
	genome := &neat.Genome{ID: -1}
	for input := 0; input < input_count; input++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: input, Type: neat.NodeInput, Activation: neat.ActivationLinear})
	}
	bias_id := input_count
	genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: bias_id, Type: neat.NodeBias, Activation: neat.ActivationLinear})
	for hidden := 0; hidden < hidden_count; hidden++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{
			ID:         input_count + 1 + hidden,
			Type:       neat.NodeHidden,
			Activation: neat.ActivationTanh,
		})
	}
	output_base := input_count + 1 + hidden_count
	for output := 0; output < output_count; output++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{
			ID:         output_base + output,
			Type:       neat.NodeOutput,
			Activation: neat.ActivationLinear,
		})
	}
	innovation := 1
	add := func(source, target int, weight float64) {

		genome.Connections = append(genome.Connections, neat.ConnectionGene{
			Innovation: innovation,
			In:         source,
			Out:        target,
			Weight:     weight,
			Enabled:    true,
		})
		innovation++

	}
	for source := 0; source <= input_count; source++ {

		for hidden := 0; hidden < hidden_count; hidden++ {
			add(source, input_count+1+hidden, rng.NormFloat64()*0.25)
		}
		for output := 0; output < output_count; output++ {
			add(source, output_base+output, rng.NormFloat64()*0.15)
		}

	}
	for hidden := 0; hidden < hidden_count; hidden++ {
		for output := 0; output < output_count; output++ {
			add(input_count+1+hidden, output_base+output, rng.NormFloat64()*0.2)
		}
	}
	return genome

}
