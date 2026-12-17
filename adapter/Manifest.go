package adapter

import "fmt"
import "strings"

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

	if len(m.Sensors) == 0 {
		return fmt.Errorf("Manifest.Validate: manifest has no sensors")
	}
	if len(m.Controls) == 0 {
		return fmt.Errorf("Manifest.Validate: manifest has no controls")
	}
	if m.InputDimensions <= 0 || m.OutputDimensions <= 0 {
		return fmt.Errorf("Manifest.Validate: manifest dimensions must be positive")
	}
	if err := validateEntries("sensor", m.Sensors, KindSensor, m.InputDimensions); err != nil {
		return err
	}
	if err := validateEntries("control", m.Controls, KindControl, m.OutputDimensions); err != nil {
		return err
	}
	return nil

}

func validateEntries(section string, entries []Entry, kind EntryKind, dimensions int) error {

	seen := make(map[string]bool, len(entries))
	offset := 0
	for index, entry := range entries {

		if strings.TrimSpace(entry.Name) == "" {
			return fmt.Errorf("Manifest.Validate: %s entry %d has empty name", section, index)
		}
		if seen[entry.Name] == true {
			return fmt.Errorf("Manifest.Validate: duplicate %s name %q", section, entry.Name)
		}
		seen[entry.Name] = true
		if entry.Kind != kind {
			return fmt.Errorf("Manifest.Validate: %s %q has kind %q", section, entry.Name, entry.Kind)
		}
		if entry.Dimensions <= 0 {
			return fmt.Errorf("Manifest.Validate: %s %q has non-positive dimensions", section, entry.Name)
		}
		if entry.Offset != offset {
			return fmt.Errorf("Manifest.Validate: %s %q offset %d, want %d", section, entry.Name, entry.Offset, offset)
		}
		offset += entry.Dimensions

	}
	if offset != dimensions {
		return fmt.Errorf("Manifest.Validate: %s dimensions sum to %d, want %d", section, offset, dimensions)
	}
	return nil

}
