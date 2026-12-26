package memorybabi

import "github.com/cookiengineer/goneat/engine/random"

// GenerateEpisodes deterministically generates a balanced set of single-fact
// stories. The same seed always yields the same episodes.
func GenerateEpisodes(seed int64, count, min_facts, max_facts int) []Episode {

	if count >= 1 {

		if min_facts < 1 {
			min_facts = 1
		}
		if max_facts < min_facts {
			max_facts = min_facts
		}
		rng := random.New(seed)
		episodes := make([]Episode, 0, count)
		for index := 0; index < count; index++ {

			query := index % PersonCount
			target := (index / PersonCount) % PlaceCount
			fact_count := min_facts + rng.Intn(max_facts-min_facts+1)
			facts := make([]Fact, fact_count)
			target_index := rng.Intn(fact_count)
			has_distractor := false
			for fact_index := 0; fact_index < fact_count; fact_index++ {
				if fact_index != target_index {

					person := rng.Intn(PersonCount)
					place := rng.Intn(PlaceCount)
					if has_distractor == false {
						// Guarantee at least one fact about another person so the task
						// cannot be solved by tracking only one row.
						offset := 1 + rng.Intn(PersonCount-1)
						person = (query + offset) % PersonCount
						has_distractor = true

					} else if fact_index > target_index && person == query {
						// A later fact must not overwrite the target.
						person = (query + 1 + rng.Intn(PersonCount-1)) % PersonCount
					}
					facts[fact_index] = Fact{Person: person, Place: place}

				} else {

					facts[fact_index] = Fact{Person: query, Place: target}
					continue

				}

			}
			episode, err := BuildEpisode(index, facts, query)
			if err == nil {

				episodes = append(episodes, episode)
			} else {
				continue
			}

		}
		return episodes

	} else {
		return nil
	}

}
