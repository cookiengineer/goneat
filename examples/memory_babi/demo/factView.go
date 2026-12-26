package memorybabi

type factView struct {
	Person     int    `json:"person"`
	PersonName string `json:"person_name"`
	Place      int    `json:"place"`
	PlaceName  string `json:"place_name"`
	Known      bool   `json:"known"`
}
