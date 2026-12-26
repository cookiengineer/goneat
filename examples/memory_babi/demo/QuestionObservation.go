package memorybabi

// QuestionObservation encodes one question as a model observation.
func QuestionObservation(person int) []float64 {

	observation := make([]float64, ObservationCount)
	if person >= 0 && person < PersonCount {
		observation[person] = 1
	}
	observation[QueryFlagIndex] = 1
	return observation

}
