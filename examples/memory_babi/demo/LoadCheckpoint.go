package memorybabi

import "encoding/json"

// LoadCheckpoint decodes checkpoint JSON bytes.
func LoadCheckpoint(data []byte) (Checkpoint, error) {

	var checkpoint Checkpoint
	if err := json.Unmarshal(data, &checkpoint); err == nil {

		return checkpoint, nil
	} else {
		return Checkpoint{}, err
	}

}
