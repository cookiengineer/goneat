package simulation

import "fmt"

func validateDone(done []bool, agent_count int) (bool, error) {
	if len(done) == agent_count {

		return allDone(done), nil
	} else {
		return false, fmt.Errorf("simulation.ValidateDone: World returned %d done flags for %d agents", len(done), agent_count)
	}

}
