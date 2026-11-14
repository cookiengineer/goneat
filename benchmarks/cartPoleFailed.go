package benchmarks

func cartPoleFailed(state [4]float64) bool {
	return state[0] < -cartXThreshold || state[0] > cartXThreshold ||
		state[2] < -cartThetaThreshold || state[2] > cartThetaThreshold
}
