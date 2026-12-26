package memorybabi

import _ "embed"

//go:embed checkpoint.json
var embeddedCheckpointJSON []byte

func applyEmbeddedCheckpoint(session *Session) error {
	checkpoint, err := LoadCheckpoint(embeddedCheckpointJSON)
	if err != nil {
		return err
	}
	return session.ApplyCheckpoint(checkpoint)
}
