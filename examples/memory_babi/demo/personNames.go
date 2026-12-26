package memorybabi

import "strings"

func personNames() string {

	names := make([]string, 0, len(people))
	for _, person := range people {
		names = append(names, person.Label)
	}
	return strings.Join(names, ", ")

}
