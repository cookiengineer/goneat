package simulation

import "encoding/json"
import "fmt"

func parseSnapshotState(data []byte) (snapshotState, error) {

	var state snapshotState
	if unmarshal_err := json.Unmarshal(data, &state); unmarshal_err != nil {
		return snapshotState{}, unmarshal_err
	}

	if state.Format == snapshotFormat {

		if state.Version >= snapshotMinVersion && state.Version <= snapshotVersion {
			return state, nil
		} else {
			return snapshotState{}, fmt.Errorf("simulation.RestoreSimulation: unsupported snapshot version %d", state.Version)
		}

	} else {
		return snapshotState{}, fmt.Errorf("simulation.RestoreSimulation: unexpected snapshot format %q", state.Format)
	}

}
