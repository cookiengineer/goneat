package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/memory/neatbridge"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

// SequenceTrainer is the public NEAT sequence-BPTT trainer. It is aliased here
// so scenario code keeps concise names while all implementation lives in
// engine/memory/neatbridge.
type SequenceTrainer = neatbridge.SequenceTrainer

// NewSequenceTrainer creates a trainer for a controller scenario.
func NewSequenceTrainer(controller *Controller, genome *neat.Genome, neat_trainer *backprop.Trainer, projector_optimizer backprop.Optimizer) (*SequenceTrainer, error) {

	if controller != nil {

		if controller.mode == ModeMemory {

			ctrl, err := controller.public()
			if err == nil {

				return neatbridge.NewSequenceTrainer(ctrl, genome, neat_trainer, projector_optimizer)
			} else {
				return nil, err
			}

		} else {
			return nil, fmt.Errorf("memorytask.NewSequenceTrainer: Unsupported mode %s", controller.mode)
		}
	} else {
		return nil, errors.New("memorytask.NewSequenceTrainer: nil controller")
	}

}
