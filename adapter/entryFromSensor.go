package adapter

import "fmt"

func entryFromSensor(sensor Sensor, seen map[string]bool) (Entry, error) {

	if sensor != nil {

		name := sensor.Name()

		if sensor.Dimensions() > 0 {

			if seen[name] == false {

				seen[name] = true
				entry := Entry{
					Name:       name,
					Kind:       KindSensor,
					Dimensions: sensor.Dimensions(),
				}

				if placed, ok := sensor.(Placed); ok == true {
					entry.Placement, entry.HasPlacement = placed.Placement()
				}
				return entry, nil

			} else {
				return Entry{}, fmt.Errorf("adapter.NewVectorizer: Duplicate sensor name %q", name)
			}

		} else {
			return Entry{}, fmt.Errorf("adapter.NewVectorizer: Sensor %q has non-positive dimensions", name)
		}

	} else {
		return Entry{}, fmt.Errorf("adapter.NewVectorizer: Nil sensor")
	}

}
