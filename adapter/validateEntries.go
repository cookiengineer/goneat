package adapter

import "fmt"
import "strings"

func validateEntries(section string, entries []Entry, kind EntryKind, dimensions int) error {

	seen := make(map[string]bool, len(entries))
	offset := 0
	for index, entry := range entries {

		if strings.TrimSpace(entry.Name) != "" {

			if seen[entry.Name] != true {

				seen[entry.Name] = true
				if entry.Kind == kind {

					if entry.Dimensions > 0 {

						if entry.Offset == offset {

							offset += entry.Dimensions
						} else {
							return fmt.Errorf("Manifest.Validate: %s %q offset %d, want %d", section, entry.Name, entry.Offset, offset)
						}
					} else {
						return fmt.Errorf("Manifest.Validate: %s %q has non-positive dimensions", section, entry.Name)
					}
				} else {
					return fmt.Errorf("Manifest.Validate: %s %q has kind %q", section, entry.Name, entry.Kind)
				}

			} else {
				return fmt.Errorf("Manifest.Validate: Duplicate %s name %q", section, entry.Name)
			}
		} else {
			return fmt.Errorf("Manifest.Validate: %s entry %d has empty name", section, index)
		}

	}
	if offset == dimensions {

		return nil
	} else {
		return fmt.Errorf("Manifest.Validate: %s dimensions sum to %d, want %d", section, offset, dimensions)
	}

}
