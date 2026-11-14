package simulation

import "os"

// LoadSimulation reads a snapshot file and restores it into the supplied
// world.
func LoadSimulation(path string, world World) (*Simulation, error) {

	data, read_err := os.ReadFile(path)
	if read_err == nil {
		return RestoreSimulation(data, world)
	} else {
		return nil, read_err
	}

}
