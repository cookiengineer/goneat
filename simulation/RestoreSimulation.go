package simulation

import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

// RestoreSimulation rebuilds a simulation from a snapshot. The caller supplies
// a fresh World of the correct concrete type; its Restore method reinstates the
// saved state. Reward/Punish callbacks are not serialized and must be
// re-registered by the caller.
func RestoreSimulation(data []byte, world World) (*Simulation, error) {

	if world != nil {

		state, state_err := parseSnapshotState(data)
		if state_err == nil {

			restore_err := world.Restore(state.World)
			if restore_err == nil {

				population, population_err := neat.ParsePopulation(state.Population)
				if population_err == nil {
					return newSimulationFromSnapshot(state, world, population), nil
				} else {
					return nil, fmt.Errorf("simulation.RestoreSimulation: Population restore: %s", population_err.Error())
				}

			} else {
				return nil, fmt.Errorf("simulation.RestoreSimulation: World restore: %s", restore_err.Error())
			}

		} else {
			return nil, state_err
		}

	} else {
		return nil, errors.New("simulation.RestoreSimulation: nil world for restore")
	}

}
