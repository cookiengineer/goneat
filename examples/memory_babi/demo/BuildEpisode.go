package memorybabi

import "fmt"

// BuildEpisode constructs an episode from a fact sequence and a query person.
// The target is the most recent fact about that person.
func BuildEpisode(index int, facts []Fact, query_person int) (Episode, error) {

	if query_person >= 0 && query_person < PersonCount {

		if len(facts) != 0 {

			target := -1
			tokens := make([]int, 0, len(facts)*4+3)
			for _, fact := range facts {
				if fact.Person >= 0 && fact.Person < PersonCount && fact.Place >= 0 && fact.Place < PlaceCount {

					if fact.Person == query_person {
						target = fact.Place
					}
					tokens = append(tokens, StatementTokens(fact)...)

				} else {
					return Episode{}, fmt.Errorf("memorybabi.BuildEpisode: Invalid fact %+v", fact)
				}

			}
			if target >= 0 {

				tokens = append(tokens, QuestionTokens(query_person)...)
				observations := encodeObservations(facts, query_person)
				targets := make([]int, len(observations))
				for i := range targets {
					targets[i] = -1
				}
				targets[len(targets)-1] = target
				episode := Episode{
					Index:        index,
					Facts:        append([]Fact(nil), facts...),
					QueryPerson:  query_person,
					TargetPlace:  target,
					Tokens:       tokens,
					Observations: observations,
					Targets:      targets,
					Label:        fmt.Sprintf("query %s -> %s (%d facts)", people[query_person].Label, places[target].Label, len(facts)),
				}
				return episode, nil

			} else {
				return Episode{}, fmt.Errorf("memorybabi.BuildEpisode: Query person is not in the story")
			}

		} else {
			return Episode{}, fmt.Errorf("memorybabi.BuildEpisode: Story has no facts")
		}
	} else {
		return Episode{}, fmt.Errorf("memorybabi.BuildEpisode: Query person %d out of range", query_person)
	}

}
