package agent

import "github.com/cookiengineer/goneat/engine/backprop"
import "fmt"

func lossFromName(name string) (backprop.Loss, error) {
	switch name {

	case "", lossMSE:
		return backprop.MSELoss{}, nil

	case lossCrossEntropy:
		return backprop.CrossEntropyLoss{}, nil

	default:
		return nil, fmt.Errorf("agent.LossFromName: Unknown loss %q", name)

	}
}
