package memorybabi

import "fmt"

// TokenLabel returns the canonical token label shown in the UI.
func TokenLabel(token int) string {

	switch {

	case token >= TokenPersonBase && token < TokenPersonBase+PersonCount:
		return "PERSON:" + people[token-TokenPersonBase].ID

	case token == TokenAt:
		return "AT"

	case token >= TokenPlaceBase && token < TokenPlaceBase+PlaceCount:
		return "PLACE:" + places[token-TokenPlaceBase].ID

	case token == TokenAsk:
		return "ASK"

	case token == TokenAnswer:
		return "ANSWER"

	case token == TokenEnd:
		return "END"

	default:
		return fmt.Sprintf("TOKEN(%d)", token)

	}

}
