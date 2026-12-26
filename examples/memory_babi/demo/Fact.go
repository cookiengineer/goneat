package memorybabi

import "fmt"

// Fact is one canonical statement: Person is at Place.
type Fact struct {
	Person int `json:"person"`
	Place  int `json:"place"`
}

func (f Fact) Text() string {
	return fmt.Sprintf("%s is in the %s.", people[f.Person].Label, places[f.Place].Label)
}
