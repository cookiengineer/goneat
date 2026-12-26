package main

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/simulation"

// PongScoreReward reports lane events as fitness but never trains. It is used
// to evaluate a frozen policy fairly (no learning during evaluation).
func PongScoreReward(step *simulation.StepContext, candidate *agent.Agent) (float64, *agent.Training) {

	world, ok := step.World.(*PongWorld)

	if ok == true {

		index := step.AgentIndex(candidate.ID)

		if index >= 0 {
			return world.Event(index), nil
		} else {
			return 0, nil
		}

	} else {
		return 0, nil
	}

}
