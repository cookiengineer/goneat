package memorydemo

func episodeViews() []taskEpisodeView {

	episodes := TaskEpisodes()
	result := make([]taskEpisodeView, 0, len(episodes))
	for index, episode := range episodes {
		result = append(result, taskEpisodeView{
			Index:  index,
			Label:  episode.Episode.Label,
			WriteA: episode.KeyA.Name + " = " + episode.ValueA.Label,
			WriteB: episode.KeyB.Name + " = " + episode.ValueB.Label,
			Query:  episode.Query.Name,
			Target: episode.Target.Label,
		})
	}
	return result

}
