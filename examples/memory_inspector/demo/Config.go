package memorydemo

import "fmt"

// Config controls deterministic training and the episode used as the learned
// memory baseline.
type Config struct {
	Seed         int64 `json:"seed"`
	Epochs       int   `json:"epochs"`
	TraceEpisode int   `json:"trace_episode"`
}

// Validate rejects configurations that cannot describe a demo run.
func (c Config) Validate() error {

	if c.Seed >= 0 {

		if c.Epochs >= 1 {

			if c.Epochs <= 2000 {

				episodes := len(TaskEpisodes())
				if c.TraceEpisode >= 0 && c.TraceEpisode < episodes {

					return nil
				} else {
					return fmt.Errorf("Config.Validate: Trace episode %d out of range [0,%d)", c.TraceEpisode, episodes)
				}

			} else {
				return fmt.Errorf("Config.Validate: Epochs must not exceed 2000, got %d", c.Epochs)
			}
		} else {
			return fmt.Errorf("Config.Validate: Epochs must be at least 1, got %d", c.Epochs)
		}
	} else {
		return fmt.Errorf("Config.Validate: Seed must be non-negative")
	}

}
