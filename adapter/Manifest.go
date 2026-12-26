package adapter

import "fmt"

// Manifest is the flat layout of a Vectorizer. It is serialized alongside a
// brain so a decoded brain reconnects to the same slots.
type Manifest struct {
	Sensors          []Entry `json:"sensors"`
	Controls         []Entry `json:"controls"`
	InputDimensions  int     `json:"input_dimensions"`
	OutputDimensions int     `json:"output_dimensions"`
}

// SensorEntry finds a sensor manifest entry by name.
func (m Manifest) SensorEntry(name string) (Entry, bool) {

	for _, entry := range m.Sensors {
		if entry.Name == name {
			return entry, true
		}
	}
	return Entry{}, false

}

// ControlEntry finds a control manifest entry by name.
func (m Manifest) ControlEntry(name string) (Entry, bool) {

	for _, entry := range m.Controls {
		if entry.Name == name {
			return entry, true
		}
	}
	return Entry{}, false

}

// Validate checks that the manifest is internally consistent.
func (m Manifest) Validate() error {

	if len(m.Sensors) != 0 {

		if len(m.Controls) != 0 {

			if m.InputDimensions > 0 && m.OutputDimensions > 0 {

				if err := validateEntries("sensor", m.Sensors, KindSensor, m.InputDimensions); err == nil {

					if err := validateEntries("control", m.Controls, KindControl, m.OutputDimensions); err == nil {

						return nil
					} else {
						return err
					}
				} else {
					return err
				}
			} else {
				return fmt.Errorf("Manifest.Validate: Manifest dimensions must be positive")
			}
		} else {
			return fmt.Errorf("Manifest.Validate: Manifest has no controls")
		}
	} else {
		return fmt.Errorf("Manifest.Validate: Manifest has no sensors")
	}

}
