package memorybabi

// QuestionTokens returns canonical parser tokens for one question.
func QuestionTokens(person int) []int {
	return []int{TokenAsk, TokenPersonBase + person, TokenAnswer}
}
