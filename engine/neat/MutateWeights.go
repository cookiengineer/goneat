package neat

import "github.com/cookiengineer/goneat/engine/random"

// MutateWeights perturbs or resets connection weights. Each connection is
// handled independently: it is reset with probability WeightResetRate, else
// perturbed with probability WeightPerturbRate.
func MutateWeights(genome *Genome, options Options, rng *random.Rand) {
	for index := range genome.Connections {

		roll := rng.Float64()
		switch {

		case roll < options.WeightResetRate:
			genome.Connections[index].Weight = rng.NormFloat64() * options.InitialWeightStdDev

		case roll < options.WeightResetRate+options.WeightPerturbRate:
			genome.Connections[index].Weight += rng.NormFloat64() * options.WeightPerturbPower

		}

	}
}
