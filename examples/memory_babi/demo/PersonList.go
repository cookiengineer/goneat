package memorybabi

// PersonList and PlaceList return copies of the supported vocabularies.
func PersonList() []Person { return append([]Person(nil), people...) }
