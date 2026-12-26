package memorybabi

// StatementObservation encodes one sentence as a model observation.
func StatementObservation(fact Fact) []float64 {

	observation := make([]float64, ObservationCount)
	if fact.Person >= 0 && fact.Person < PersonCount {
		observation[fact.Person] = 1
	}
	if fact.Place >= 0 && fact.Place < PlaceCount {
		observation[PersonCount+fact.Place] = 1
	}
	return observation

}
