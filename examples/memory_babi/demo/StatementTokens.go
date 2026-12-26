package memorybabi

// StatementTokens returns canonical parser tokens for one statement.
func StatementTokens(fact Fact) []int {
	return []int{
		TokenPersonBase + fact.Person,
		TokenAt,
		TokenPlaceBase + fact.Place,
		TokenEnd,
	}
}
