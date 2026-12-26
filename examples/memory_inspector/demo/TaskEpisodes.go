package memorydemo

// TaskEpisodes enumerates all eight value/query combinations. Each episode
// writes two key/value pairs, leaves one idle tick, then queries one key.
func TaskEpisodes() []TaskEpisode {

	keys := TaskKeyList()
	values := TaskValueList()
	result := make([]TaskEpisode, 0, 8)
	for _, value_a := range values {
		for _, value_b := range values {
			for query_index, query := range keys {

				observations := [][]float64{
					{1, keys[0].X, keys[0].Y, value_a.Value, 0, 0, 0},
					{1, keys[1].X, keys[1].Y, value_b.Value, 0, 0, 0},
					{0, 0, 0, 0, 0, 0, 0},
					{0, 0, 0, 0, 1, query.X, query.Y},
				}
				target_value := value_a
				if query_index == 1 {
					target_value = value_b
				}
				target := target_value.Class
				label := "A=" + value_a.Label + ", B=" + value_b.Label + ", query " + query.Name
				result = append(result, TaskEpisode{
					Episode: Episode{
						Observations: observations,
						Target:       target,
						Label:        label,
					},
					KeyA:   keys[0],
					KeyB:   keys[1],
					ValueA: value_a,
					ValueB: value_b,
					Target: target_value,
					Query:  query,
					WriteA: 0,
					WriteB: 1,
					Read:   3,
				})

			}
		}
	}
	return result

}
