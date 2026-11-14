package simulation

import "github.com/cookiengineer/goneat/agent"
import "errors"

func validate(world World, agents []*agent.Agent) error {

	if world != nil {

		if len(agents) > 0 {

			if world.SensorDimensions() > 0 && world.ControlDimensions() > 0 {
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
