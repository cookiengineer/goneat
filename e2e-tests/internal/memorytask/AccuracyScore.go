package memorytask

// AccuracyScore returns 1 when the final action matches the episode target.
func AccuracyScore(episode Episode, actions []int) float64 {

	if len(actions) != 0 {

		if actions[len(actions)-1] != episode.Target {

			return 0
		} else {
			return 1
		}
	} else {
		return 0
	}

}
