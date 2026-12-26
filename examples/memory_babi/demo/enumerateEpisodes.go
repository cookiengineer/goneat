package memorybabi

func enumerateEpisodes(fact_count, limit int) []Episode {

	if fact_count >= 1 && limit >= 1 {

		result := make([]Episode, 0, limit)
		prefix := make([]Fact, 0, fact_count)
		var visit func(remaining int)
		visit = func(remaining int) {
			if len(result) < limit {

				if remaining != 0 {

					for person := 0; person < PersonCount && len(result) < limit; person++ {
						for place := 0; place < PlaceCount && len(result) < limit; place++ {

							prefix = append(prefix, Fact{Person: person, Place: place})
							visit(remaining - 1)
							prefix = prefix[:len(prefix)-1]

						}
					}
				} else {

					for query := 0; query < PersonCount && len(result) < limit; query++ {

						present := false
						for _, fact := range prefix {
							if fact.Person == query {

								present = true
								break

							}
						}
						if present != false {

							episode, err := BuildEpisode(len(result), prefix, query)
							if err == nil {
								result = append(result, episode)
							}

						} else {
							continue
						}

					}
					return

				}
			} else {
				return
			}

		}
		visit(fact_count)
		return result

	} else {
		return nil
	}

}
