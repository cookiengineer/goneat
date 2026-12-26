package memorybabi

// TokenKind classifies a token for compact UI labels.
func TokenKind(token int) string {

	switch {

	case token >= TokenPersonBase && token < TokenPersonBase+PersonCount:
		return "person"

	case token == TokenAt:
		return "relation"

	case token >= TokenPlaceBase && token < TokenPlaceBase+PlaceCount:
		return "place"

	case token == TokenAsk:
		return "ask"

	case token == TokenAnswer:
		return "answer"

	case token == TokenEnd:
		return "end"

	default:
		return "unknown"

	}

}
