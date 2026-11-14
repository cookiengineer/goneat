package simulation

import "encoding/json"

type snapshotState struct {
	Format        string          `json:"format"`
	Version       int             `json:"version"`
	Seed          int64           `json:"seed"`
	Generation    int             `json:"generation"`
	Ticks         int             `json:"ticks"`
	DT            float64         `json:"dt"`
	AutoSavePath  string          `json:"auto_save_path,omitempty"`
	AutoSaveEvery int             `json:"auto_save_every,omitempty"`
	World         json.RawMessage `json:"world"`
	Population    json.RawMessage `json:"population"`
}
