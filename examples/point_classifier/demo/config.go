package pointclassifier

import "fmt"
import "math"

// Config controls the point-classifier demo's evolution and gradient training.
type Config struct {
	Seed                int64   `json:"seed"`
	PopulationSize      int     `json:"population_size"`
	AddLinkRate         float64 `json:"add_link_rate"`
	AddNodeRate         float64 `json:"add_node_rate"`
	SurvivalRate        float64 `json:"survival_rate"`
	InitialWeightStdDev float64 `json:"initial_weight_std_dev"`
	LearningRate        float64 `json:"learning_rate"`
	WeightDecay         float64 `json:"weight_decay"`
	GradientClip        float64 `json:"gradient_clip"`
	WeightRange         float64 `json:"weight_range"`
	BackpropIterations  int     `json:"backprop_iterations"`
	ConnectionPenalty   float64 `json:"connection_penalty"`
}

// DefaultConfig returns browser-friendly defaults for the demo.
func DefaultConfig() Config {
	return Config{
		Seed:                1,
		PopulationSize:      80,
		AddLinkRate:         0.25,
		AddNodeRate:         0.12,
		SurvivalRate:        0.25,
		InitialWeightStdDev: 0.6,
		LearningRate:        0.01,
		WeightDecay:         0.0001,
		GradientClip:        5.0,
		WeightRange:         6.0,
		BackpropIterations:  4,
		ConnectionPenalty:   0.03,
	}
}

// Validate rejects nonsensical training configurations.
func (c Config) Validate() error {

	if c.PopulationSize < 2 || c.PopulationSize > 1000 {
		return fmt.Errorf("Config.Validate: population size %d out of range [2, 1000]", c.PopulationSize)
	}
	if math.IsNaN(c.AddLinkRate) || c.AddLinkRate < 0 || c.AddLinkRate > 1 ||
		math.IsNaN(c.AddNodeRate) || c.AddNodeRate < 0 || c.AddNodeRate > 1 {
		return fmt.Errorf("Config.Validate: structural mutation rates must be within [0, 1]")
	}
	if math.IsNaN(c.SurvivalRate) || c.SurvivalRate <= 0 || c.SurvivalRate > 1 {
		return fmt.Errorf("Config.Validate: survival rate must be within (0, 1]")
	}
	if math.IsNaN(c.InitialWeightStdDev) || c.InitialWeightStdDev < 0 {
		return fmt.Errorf("Config.Validate: initial weight spread must be non-negative")
	}
	if math.IsNaN(c.LearningRate) || c.LearningRate < 0 || c.LearningRate > 1 {
		return fmt.Errorf("Config.Validate: learning rate must be within [0, 1]")
	}
	if math.IsNaN(c.WeightDecay) || c.WeightDecay < 0 {
		return fmt.Errorf("Config.Validate: weight decay must be non-negative")
	}
	if math.IsNaN(c.GradientClip) || c.GradientClip < 0 {
		return fmt.Errorf("Config.Validate: gradient clip must be non-negative")
	}
	if math.IsNaN(c.WeightRange) || c.WeightRange < 0 {
		return fmt.Errorf("Config.Validate: weight range must be non-negative")
	}
	if c.BackpropIterations < 0 || c.BackpropIterations > 1000 {
		return fmt.Errorf("Config.Validate: backprop iterations %d out of range [0, 1000]", c.BackpropIterations)
	}
	if math.IsNaN(c.ConnectionPenalty) || c.ConnectionPenalty < 0 {
		return fmt.Errorf("Config.Validate: connection penalty must be non-negative")
	}
	return nil

}
