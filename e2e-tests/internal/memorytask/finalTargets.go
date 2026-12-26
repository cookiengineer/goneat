package memorytask

import "errors"

func finalTargets(episode Episode) ([]int, error) {

	if len(episode.Observations) != 0 {

		targets := make([]int, len(episode.Observations))
		for i := range targets {
			targets[i] = -1
		}
		targets[len(targets)-1] = episode.Target
		return targets, nil

	} else {
		return nil, errors.New("memorytask.EvolveHybrid: episode has no observations")
	}

}
