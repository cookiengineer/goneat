package neat

// DefaultOptions returns sensible defaults for the given input/output counts.
func DefaultOptions(input_count, output_count int) Options {
	return Options{
		InputCount:  input_count,
		OutputCount: output_count,

		PopulationSize: 150,
		Seed:           1,

		InitialConnectionRate: 1.0,
		InitialWeightStdDev:   1.0,
		OutputActivation:      ActivationSigmoid,
		ActivationOptions:     DefaultActivations(),

		WeightPerturbRate:  0.8,
		WeightResetRate:    0.1,
		WeightPerturbPower: 0.5,

		AddLinkRate:      0.08,
		AddNodeRate:      0.03,
		ToggleEnableRate: 0.01,

		PruneLinkRate: 0.10,
		PruneNodeRate: 0.03,

		Phases: defaultPhaseOptions(),

		CompatibilityThreshold: 3.0,
		CompatibilityModifier:  0.3,
		TargetSpeciesCount:     0,

		CompatibilityExcessCoefficient:   1.0,
		CompatibilityDisjointCoefficient: 1.0,
		CompatibilityWeightCoefficient:   0.4,

		Elitism:         1,
		StagnationLimit: 15,
		SurvivalRate:    0.2,
	}
}
