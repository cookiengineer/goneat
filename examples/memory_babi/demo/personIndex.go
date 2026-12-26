package memorybabi

import "strings"

func personIndex(word string) int {

	for index, person := range people {
		if strings.EqualFold(word, person.ID) || strings.EqualFold(word, person.Label) {
			return index
		}
	}
	return -1

}
