package neat

import "fmt"

// UnknownNodeTypeError is returned when decoding an unrecognized node type.
type UnknownNodeTypeError struct {
	Name string
}

func (e *UnknownNodeTypeError) Error() string {
	return fmt.Sprintf("UnknownNodeTypeError.Error: unknown node type %q", e.Name)
}
