package neat

var activationByName = func() map[string]ActivationType {

	result := make(map[string]ActivationType, len(activationNames))
	for kind, name := range activationNames {
		result[name] = kind
	}
	return result

}()
