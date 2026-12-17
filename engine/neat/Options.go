package neat

import "fmt"
import "math"

// Options configures genome construction, mutation, speciation and
// reproduction. The zero value is not usable; call DefaultOptions.
type Options struct {
	InputCount  int
	OutputCount int

	// PopulationSize is the number of genomes per generation.
	PopulationSize int
	// Seed makes the whole run reproducible.
	Seed int64

	// InitialConnectionRate is the probability of wiring a base connection
	// (input or bias to output) when a genome is created.
	InitialConnectionRate float64
	// InitialWeightStdDev is the standard deviation of initial weights.
	InitialWeightStdDev float64
	// OutputActivation is the activation used for output nodes.
	OutputActivation ActivationType
	// ActivationOptions is the pool of activations for new hidden nodes.
	ActivationOptions []ActivationType

	// WeightPerturbRate is the per-connection probability of adding gaussian
	// noise to a weight during mutation.
	WeightPerturbRate float64
	// WeightResetRate is the per-connection probability of replacing a weight
	// with a fresh random value during mutation.
	WeightResetRate float64
	// WeightPerturbPower is the standard deviation of weight noise.
	WeightPerturbPower float64

	// AddLinkRate is the probability of adding a connection during mutation.
	AddLinkRate float64
	// AddNodeRate is the probability of splitting a connection during mutation.
	AddNodeRate float64
	// ToggleEnableRate is the probability of toggling a connection's enabled
	// state during mutation.
	ToggleEnableRate float64

	// PruneLinkRate is the probability of removing an enabled connection
	// during a prune phase.
	PruneLinkRate float64
	// PruneNodeRate is the probability of removing a hidden node during a
	// prune phase.
	PruneNodeRate float64

	// Phases configures phased searching (complexify / simplify / backprop).
	Phases PhaseOptions

	// CompatibilityThreshold is the initial speciation distance threshold.
	CompatibilityThreshold float64
	// CompatibilityModifier is added/subtracted from the threshold to steer the
	// species count towards TargetSpeciesCount.
	CompatibilityModifier float64
	// TargetSpeciesCount is the species count the threshold tries to maintain.
	// Zero disables dynamic adjustment.
	TargetSpeciesCount int

	// CompatibilityExcessCoefficient weights excess genes (c1).
	CompatibilityExcessCoefficient float64
	// CompatibilityDisjointCoefficient weights disjoint genes (c2).
	CompatibilityDisjointCoefficient float64
	// CompatibilityWeightCoefficient weights average weight differences (c3).
	CompatibilityWeightCoefficient float64

	// Elitism is the number of best genomes copied unchanged into the next
	// generation.
	Elitism int
	// StagnationLimit is the number of generations a species may not improve
	// before it is removed.
	StagnationLimit int
	// SurvivalRate is the fraction of each species kept for reproduction.
	SurvivalRate float64
}

// Validate returns an error if the options cannot produce a valid population.
func (o Options) Validate() error {

	if o.InputCount < 0 || o.OutputCount <= 0 {
		return fmt.Errorf("Options.Validate: invalid topology (%d inputs, %d outputs)", o.InputCount, o.OutputCount)
	}
	if o.PopulationSize < 2 {
		return fmt.Errorf("Options.Validate: population size must be at least 2, got %d", o.PopulationSize)
	}
	if len(o.ActivationOptions) == 0 {
		return fmt.Errorf("Options.Validate: at least one activation option is required")
	}
	for _, activation := range o.ActivationOptions {
		if activation > ActivationAdd {
			return fmt.Errorf("Options.Validate: unknown activation %d", activation)
		}
	}
	if o.OutputActivation > ActivationAdd {
		return fmt.Errorf("Options.Validate: unknown output activation %d", o.OutputActivation)
	}
	for name, value := range map[string]float64{
		"InitialConnectionRate":            o.InitialConnectionRate,
		"WeightPerturbRate":                o.WeightPerturbRate,
		"WeightResetRate":                  o.WeightResetRate,
		"AddLinkRate":                      o.AddLinkRate,
		"AddNodeRate":                      o.AddNodeRate,
		"ToggleEnableRate":                 o.ToggleEnableRate,
		"PruneLinkRate":                    o.PruneLinkRate,
		"PruneNodeRate":                    o.PruneNodeRate,
		"SurvivalRate":                     o.SurvivalRate,
		"CompatibilityThreshold":           o.CompatibilityThreshold,
		"CompatibilityModifier":            o.CompatibilityModifier,
		"CompatibilityExcessCoefficient":   o.CompatibilityExcessCoefficient,
		"CompatibilityDisjointCoefficient": o.CompatibilityDisjointCoefficient,
		"CompatibilityWeightCoefficient":   o.CompatibilityWeightCoefficient,
	} {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("Options.Validate: %s must be finite", name)
		}
	}
	if o.InitialConnectionRate < 0 || o.InitialConnectionRate > 1 ||
		o.WeightPerturbRate < 0 || o.WeightPerturbRate > 1 ||
		o.WeightResetRate < 0 || o.WeightResetRate > 1 ||
		o.AddLinkRate < 0 || o.AddLinkRate > 1 ||
		o.AddNodeRate < 0 || o.AddNodeRate > 1 ||
		o.ToggleEnableRate < 0 || o.ToggleEnableRate > 1 ||
		o.PruneLinkRate < 0 || o.PruneLinkRate > 1 ||
		o.PruneNodeRate < 0 || o.PruneNodeRate > 1 {
		return fmt.Errorf("Options.Validate: mutation probabilities must be within [0, 1]")
	}
	if o.InitialWeightStdDev < 0 || o.WeightPerturbPower < 0 {
		return fmt.Errorf("Options.Validate: weight spreads must be non-negative")
	}
	if o.SurvivalRate <= 0 || o.SurvivalRate > 1 {
		return fmt.Errorf("Options.Validate: survival rate must be within (0, 1]")
	}
	if o.Elitism < 0 {
		return fmt.Errorf("Options.Validate: elitism must be non-negative")
	}
	if o.StagnationLimit < 0 {
		return fmt.Errorf("Options.Validate: stagnation limit must be non-negative")
	}
	if o.CompatibilityThreshold < 0 || o.CompatibilityModifier < 0 {
		return fmt.Errorf("Options.Validate: compatibility threshold and modifier must be non-negative")
	}
	if o.CompatibilityExcessCoefficient < 0 ||
		o.CompatibilityDisjointCoefficient < 0 ||
		o.CompatibilityWeightCoefficient < 0 {
		return fmt.Errorf("Options.Validate: compatibility coefficients must be non-negative")
	}
	if o.TargetSpeciesCount < 0 {
		return fmt.Errorf("Options.Validate: target species count must be non-negative")
	}
	if o.Phases.Mode > PhaseHybrid {
		return fmt.Errorf("Options.Validate: unknown phase mode %d", o.Phases.Mode)
	}
	if o.Phases.Duration < 0 || o.Phases.StallLimit < 0 || o.Phases.TrainIterations < 0 {
		return fmt.Errorf("Options.Validate: phase counters must be non-negative")
	}
	for _, phase := range o.Phases.Schedule {
		if phase > PhaseHybrid {
			return fmt.Errorf("Options.Validate: unknown phase %d in schedule", phase)
		}
	}
	return nil

}
