package memorybabi

import "strings"

func placeIndex(word string) int {

	for index, place := range places {
		if strings.EqualFold(word, place.ID) || strings.EqualFold(word, place.Label) {
			return index
		}
	}
	return -1

}
