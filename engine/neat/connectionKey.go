package neat

// connectionKey identifies a connection by its endpoints for innovation
// numbering.
type connectionKey struct {
	In  int
	Out int
}
