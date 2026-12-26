package backprop

import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "fmt"
import "math"

// Trainer applies gradients produced by a Graph to a genome's connection
// weights, using a persistent Optimizer so momentum and adaptive state
// survive across calls.
type Trainer struct {
	optimizer   Optimizer
	weightRange float64
}

// NewTrainer creates a trainer. weight_range clips weights to
// [-weight_range, weight_range]; a value <= 0 disables clipping.
func NewTrainer(optimizer Optimizer, weight_range float64) *Trainer {
	return &Trainer{optimizer: optimizer, weightRange: weight_range}
}

// Optimizer returns the underlying optimizer.
func (t *Trainer) Optimizer() Optimizer { return t.optimizer }

// Learn performs a single forward/backward pass and updates the genome
// weights. If network is nil it is built from the genome. The loss value is
// returned.
func (t *Trainer) Learn(genome *neat.Genome, network *neat.Network, inputs, targets []float64, loss Loss) (float64, error) {

	if network == nil {

		built, err := neat.NewNetwork(genome)
		if err == nil {
			network = built
		} else {
			return 0, err
		}

	}

	graph := NewGraph(network)
	if _, err := graph.Forward(inputs); err == nil {

		value, err := graph.Backward(loss, targets)
		if err == nil {

			t.ApplyGradients(genome, graph.WeightGradients())
			return value, nil

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

// ApplyGradients updates every enabled connection using its gradient (zero if
// none was produced) and clips the result.
func (t *Trainer) ApplyGradients(genome *neat.Genome, gradients map[int]float64) {
	for index := range genome.Connections {

		connection := &genome.Connections[index]
		if connection.Enabled == true {

			gradient := gradients[connection.Innovation]
			updated := t.optimizer.Update(connection.Innovation, connection.Weight, gradient)
			if t.weightRange > 0 {
				if updated > t.weightRange {
					updated = t.weightRange
				} else if updated < -t.weightRange {
					updated = -t.weightRange
				}
			}
			if math.IsNaN(updated) != true && math.IsInf(updated, 0) != true {
				connection.Weight = updated
			}

		}

	}
}

// MarshalJSON serializes the trainer and its optimizer state.
func (t *Trainer) MarshalJSON() ([]byte, error) {

	encoded, err := json.Marshal(t.optimizer)
	if err == nil {

		return json.Marshal(trainerState{
			Optimizer:   encoded,
			Kind:        t.optimizer.Kind(),
			WeightRange: t.weightRange,
		})

	} else {
		return nil, err
	}

}

// UnmarshalJSON restores a trainer and its optimizer state.
func (t *Trainer) UnmarshalJSON(data []byte) error {

	var state trainerState
	if err := json.Unmarshal(data, &state); err == nil {

		switch state.Kind {

		case "sgd":
			optimizer := NewSGD(0, 0)
			if err := json.Unmarshal(state.Optimizer, optimizer); err == nil {
				t.optimizer = optimizer
			} else {
				return err
			}

		case "rmsprop":
			optimizer := NewRMSProp(0, 0, 0, 0, 0)
			if err := json.Unmarshal(state.Optimizer, optimizer); err == nil {
				t.optimizer = optimizer
			} else {
				return err
			}

		default:
			return fmt.Errorf("Trainer.UnmarshalJSON: Unknown optimizer kind %q", state.Kind)

		}
		t.weightRange = state.WeightRange
		return nil

	} else {
		return err
	}

}

// TrainerFromState restores a trainer from JSON.
func TrainerFromState(data []byte) (*Trainer, error) {

	trainer := &Trainer{}
	if err := json.Unmarshal(data, trainer); err == nil {
		return trainer, nil
	} else {
		return nil, err
	}

}

// SetRate updates the learning rate of the underlying optimizer.
func (t *Trainer) SetRate(rate float64) {
	switch optimizer := t.optimizer.(type) {

	case *SGD:
		optimizer.Rate = rate

	case *RMSProp:
		optimizer.Rate = rate

	}
}

// Rate returns the current learning rate, or 0 if unknown.
func (t *Trainer) Rate() float64 {

	switch optimizer := t.optimizer.(type) {

	case *SGD:
		return optimizer.Rate

	case *RMSProp:
		return optimizer.Rate

	}
	return 0

}

// WeightRange returns the weight clipping bound.
func (t *Trainer) WeightRange() float64 { return t.weightRange }
