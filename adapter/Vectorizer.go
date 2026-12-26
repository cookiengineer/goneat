package adapter

import "fmt"

// Vectorizer aggregates sensors and controls and flattens them into frames.
type Vectorizer struct {
	sensors  []Sensor
	controls []Control
	manifest Manifest
}

// NewVectorizer builds a vectorizer and computes its manifest. It returns an
// error if any adapter reports non-positive dimensions or a duplicate name.
func NewVectorizer(sensors []Sensor, controls []Control) (*Vectorizer, error) {

	vectorizer := &Vectorizer{
		sensors:  append([]Sensor(nil), sensors...),
		controls: append([]Control(nil), controls...),
	}

	seen_sensors := map[string]bool{}
	seen_controls := map[string]bool{}

	offset := 0
	for _, sensor := range sensors {

		entry, err := entryFromSensor(sensor, seen_sensors)

		if err == nil {

			entry.Offset = offset
			vectorizer.manifest.Sensors = append(vectorizer.manifest.Sensors, entry)
			offset += entry.Dimensions

		} else {
			return nil, err
		}

	}
	vectorizer.manifest.InputDimensions = offset

	offset = 0
	for _, control := range controls {

		entry, err := entryFromControl(control, seen_controls)

		if err == nil {

			entry.Offset = offset
			vectorizer.manifest.Controls = append(vectorizer.manifest.Controls, entry)
			offset += entry.Dimensions

		} else {
			return nil, err
		}

	}
	vectorizer.manifest.OutputDimensions = offset

	err := vectorizer.manifest.Validate()

	if err == nil {
		return vectorizer, nil
	} else {
		return nil, err
	}

}

// Manifest returns the computed layout.
func (v *Vectorizer) Manifest() Manifest {
	return v.manifest
}

// Sensors returns the registered sensors.
func (v *Vectorizer) Sensors() []Sensor {
	return v.sensors
}

// Controls returns the registered controls.
func (v *Vectorizer) Controls() []Control {
	return v.controls
}

// InputDimensions returns the size of a sensor frame.
func (v *Vectorizer) InputDimensions() int {
	return v.manifest.InputDimensions
}

// OutputDimensions returns the size of a control frame.
func (v *Vectorizer) OutputDimensions() int {
	return v.manifest.OutputDimensions
}

// Sense concatenates all sensor readings into frame. It grows frame if it is
// too small and returns the populated slice. Reusing a caller-owned buffer
// avoids allocations in the hot path.
func (v *Vectorizer) Sense(frame []float64) []float64 {

	encoded, err := v.SenseChecked(frame)
	if err == nil {
		return encoded
	} else {

		required := v.manifest.InputDimensions
		if cap(frame) >= required {
			frame = frame[:required]
		} else {
			frame = make([]float64, required)
		}
		clear(frame)
		return frame

	}

}

// SenseChecked concatenates all sensor readings and reports length mismatches
// returned by adapters.
func (v *Vectorizer) SenseChecked(frame []float64) ([]float64, error) {

	required := v.manifest.InputDimensions

	if cap(frame) >= required {
		frame = frame[:required]
	} else {
		frame = make([]float64, required)
	}
	clear(frame)

	offset := 0
	for _, sensor := range v.sensors {

		values := sensor.Sense()
		if len(values) == sensor.Dimensions() {

			copy(frame[offset:offset+sensor.Dimensions()], values)
			offset += sensor.Dimensions()

		} else {
			return nil, fmt.Errorf("Vectorizer.Sense: Sensor %q returned %d values, want %d", sensor.Name(), len(values), sensor.Dimensions())
		}

	}
	return frame, nil

}

// ApplyControls slices a control frame and forwards each part to its control.
func (v *Vectorizer) ApplyControls(frame []float64) error {

	if len(frame) >= v.manifest.OutputDimensions {

		for _, control := range v.controls {

			if err := v.applyControl(control, frame); err == nil {
				continue
			} else {
				return err
			}

		}
		return nil

	} else {
		return fmt.Errorf("Vectorizer.ApplyControls: Control frame too short: %d < %d", len(frame), v.manifest.OutputDimensions)
	}

}

func (v *Vectorizer) applyControl(control Control, frame []float64) error {

	entry, ok := v.manifest.ControlEntry(control.Name())

	if ok == true {

		if err := control.Control(frame[entry.Offset : entry.Offset+entry.Dimensions]); err == nil {
			return nil
		} else {
			return fmt.Errorf("Vectorizer.ApplyControls: Control %q: %s", control.Name(), err.Error())
		}

	} else {
		return fmt.Errorf("Vectorizer.ApplyControls: Missing manifest entry for control %q", control.Name())
	}

}
