package memorytask

// ScoreFunc scores a rollout against an episode. Higher is better.
type ScoreFunc func(episode Episode, actions []int) float64
