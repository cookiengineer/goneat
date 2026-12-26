package memorybabi

func applyEmbeddedCheckpoint(session *Session) error {

	checkpoint, err := LoadCheckpoint(embeddedCheckpointJSON)
	if err == nil {

		return session.ApplyCheckpoint(checkpoint)
	} else {
		return err
	}

}
