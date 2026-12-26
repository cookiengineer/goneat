package memorybabi

func encodeObservations(facts []Fact, query_person int) [][]float64 {

	observations := make([][]float64, 0, len(facts)+1)
	for _, fact := range facts {
		observations = append(observations, StatementObservation(fact))
	}
	observations = append(observations, QuestionObservation(query_person))
	return observations

}
