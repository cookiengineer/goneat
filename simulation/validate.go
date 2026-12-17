package simulation

import "github.com/cookiengineer/goneat/agent"
import "errors"
import "fmt"

func validate(world World, agents []*agent.Agent) error {

	if world != nil {

		if len(agents) > 0 {

			if world.SensorDimensions() > 0 && world.ControlDimensions() > 0 {
				for _, current := range agents {
					if current == nil {
						return errors.New("simulation.validate: nil agent")
					}
				}
				return nil
			} else {
				return errors.New("simulation.validate: world dimensions must be positive")
			}

		} else {
			return errors.New("simulation.validate: no agents")
		}

	} else {
		return errors.New("simulation.validate: nil world")
	}

}

func validateSensorFrames(world World, agents []*agent.Agent) ([][]float64, error) {

	sensors := world.Sensors()
	if len(sensors) != len(agents) {
		return nil, fmt.Errorf("simulation: world returned %d sensor frames for %d agents", len(sensors), len(agents))
	}
	dimensions := world.SensorDimensions()
	for index, frame := range sensors {
		if len(frame) != dimensions {
			return nil, fmt.Errorf("simulation: sensor frame %d has length %d, want %d", index, len(frame), dimensions)
		}
	}
	return sensors, nil

}

func validateDone(done []bool, agent_count int) (bool, error) {
	if len(done) != agent_count {
		return false, fmt.Errorf("simulation: world returned %d done flags for %d agents", len(done), agent_count)
	}
	return allDone(done), nil
}
