package memorydemo

func traceRole(episode TaskEpisode, tick int) string {

	switch tick {

	case episode.WriteA:
		return "Write " + episode.KeyA.Name + " = " + episode.ValueA.Label

	case episode.WriteB:
		return "Write " + episode.KeyB.Name + " = " + episode.ValueB.Label

	case episode.Read:
		return "Query " + episode.Query.Name + " (expect " + episode.Target.Label + ")"

	default:
		return "Idle tick"

	}

}
