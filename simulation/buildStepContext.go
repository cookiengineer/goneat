package simulation

import "github.com/cookiengineer/goneat/agent"

// buildStepContext assembles the per-tick context handed to callbacks.
func buildStepContext(tick int, world World, sensors, controls [][]float64, agents []*agent.Agent) *StepContext {

	ids := make([]string, len(agents))
	for index, current := range agents {
		ids[index] = current.ID
	}

	return &StepContext{
		Tick:     tick,
		World:    world,
		Sensors:  sensors,
		Controls: controls,
		AgentIDs: ids,
	}

}
