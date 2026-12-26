package adapter

import "fmt"

func entryFromControl(control Control, seen map[string]bool) (Entry, error) {

	if control != nil {

		name := control.Name()

		if control.Dimensions() > 0 {

			if seen[name] == false {

				seen[name] = true
				entry := Entry{
					Name:       name,
					Kind:       KindControl,
					Dimensions: control.Dimensions(),
				}

				if placed, ok := control.(Placed); ok == true {
					entry.Placement, entry.HasPlacement = placed.Placement()
				}
				return entry, nil

			} else {
				return Entry{}, fmt.Errorf("adapter.NewVectorizer: Duplicate control name %q", name)
			}

		} else {
			return Entry{}, fmt.Errorf("adapter.NewVectorizer: Control %q has non-positive dimensions", name)
		}

	} else {
		return Entry{}, fmt.Errorf("adapter.NewVectorizer: Nil control")
	}

}
