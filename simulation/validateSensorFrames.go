package simulation

import "github.com/cookiengineer/goneat/agent"
import "fmt"

func validateSensorFrames(world World, agents []*agent.Agent) ([][]float64, error) {

	sensors := world.Sensors()
	if len(sensors) == len(agents) {

		dimensions := world.SensorDimensions()
		for index, frame := range sensors {
			if len(frame) != dimensions {
				return nil, fmt.Errorf("simulation.ValidateSensorFrames: Sensor frame %d has length %d, want %d", index, len(frame), dimensions)
			}
		}
		return sensors, nil

	} else {
		return nil, fmt.Errorf("simulation.ValidateSensorFrames: World returned %d sensor frames for %d agents", len(sensors), len(agents))
	}

}
