package simulation

import "encoding/json"
import "fmt"

func parseSnapshotState(data []byte) (snapshotState, error) {

	var state snapshotState
	if unmarshal_err := json.Unmarshal(data, &state); unmarshal_err == nil {

		if state.Format == snapshotFormat {

			if state.Version >= snapshotMinVersion && state.Version <= snapshotVersion {
				return state, nil
			} else {
				return snapshotState{}, fmt.Errorf("simulation.RestoreSimulation: Unsupported snapshot version %d", state.Version)
			}

		} else {
			return snapshotState{}, fmt.Errorf("simulation.RestoreSimulation: Unexpected snapshot format %q", state.Format)
		}
	} else {
		return snapshotState{}, unmarshal_err
	}

}
