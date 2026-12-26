package agent

import "github.com/cookiengineer/goneat/engine/backprop"

func lossName(loss backprop.Loss) string {
	switch loss.(type) {

	case backprop.CrossEntropyLoss:
		return lossCrossEntropy

	default:
		return lossMSE

	}
}
