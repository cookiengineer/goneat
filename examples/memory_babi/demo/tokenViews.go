package memorybabi

func tokenViews(tokens []int) []TokenView {

	views := make([]TokenView, len(tokens))
	for index, token := range tokens {
		views[index] = TokenView{
			Index: index,
			ID:    token,
			Label: TokenLabel(token),
			Kind:  TokenKind(token),
		}
	}
	return views

}
