package memorybabi

import "fmt"

// Config controls deterministic training of the mini bAbI task.
type Config struct {
	Seed       int64 `json:"seed"`
	Epochs     int   `json:"epochs"`
	Pretrained bool  `json:"pretrained"`
}

// Validate rejects configurations that cannot describe a training run.
func (c Config) Validate() error {
	if c.Seed >= 0 {

		if c.Epochs >= 1 && c.Epochs <= 2000 {

			return nil
		} else {
			return fmt.Errorf("Config.Validate: Epochs must be within [1,2000], got %d", c.Epochs)
		}
	} else {
		return fmt.Errorf("Config.Validate: Seed must be non-negative")
	}

}
