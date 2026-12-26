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

// Validate rejects nonsensical training configurations.
func (c Config) Validate() error {

	if c.PopulationSize >= 2 && c.PopulationSize <= 1000 {

		if math.IsNaN(c.AddLinkRate) == false && c.AddLinkRate >= 0 && c.AddLinkRate <= 1 &&
			math.IsNaN(c.AddNodeRate) == false && c.AddNodeRate >= 0 && c.AddNodeRate <= 1 {

			if math.IsNaN(c.SurvivalRate) == false && c.SurvivalRate > 0 && c.SurvivalRate <= 1 {

				if math.IsNaN(c.InitialWeightStdDev) == false && c.InitialWeightStdDev >= 0 {

					if math.IsNaN(c.LearningRate) == false && c.LearningRate >= 0 && c.LearningRate <= 1 {

						if math.IsNaN(c.WeightDecay) == false && c.WeightDecay >= 0 {

							if math.IsNaN(c.GradientClip) == false && c.GradientClip >= 0 {

								if math.IsNaN(c.WeightRange) == false && c.WeightRange >= 0 {

									if c.BackpropIterations >= 0 && c.BackpropIterations <= 1000 {

										if math.IsNaN(c.ConnectionPenalty) == false && c.ConnectionPenalty >= 0 {

											return nil
										} else {
											return fmt.Errorf("Config.Validate: Connection penalty must be non-negative")
										}
									} else {
										return fmt.Errorf("Config.Validate: Backprop iterations %d out of range [0, 1000]", c.BackpropIterations)
									}
								} else {
									return fmt.Errorf("Config.Validate: Weight range must be non-negative")
								}
							} else {
								return fmt.Errorf("Config.Validate: Gradient clip must be non-negative")
							}
						} else {
							return fmt.Errorf("Config.Validate: Weight decay must be non-negative")
						}
					} else {
						return fmt.Errorf("Config.Validate: Learning rate must be within [0, 1]")
					}
				} else {
					return fmt.Errorf("Config.Validate: Initial weight spread must be non-negative")
				}
			} else {
				return fmt.Errorf("Config.Validate: Survival rate must be within (0, 1]")
			}
		} else {
			return fmt.Errorf("Config.Validate: Structural mutation rates must be within [0, 1]")
		}
	} else {
		return fmt.Errorf("Config.Validate: Population size %d out of range [2, 1000]", c.PopulationSize)
	}

}
