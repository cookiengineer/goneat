package memorybabi

import "strings"

func placeNames() string {

	names := make([]string, 0, len(places))
	for _, place := range places {
		names = append(names, place.Label)
	}
	return strings.Join(names, ", ")

}
