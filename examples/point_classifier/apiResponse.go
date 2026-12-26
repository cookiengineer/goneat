//go:build js && wasm

package main

import demo "github.com/cookiengineer/goneat/examples/point_classifier/demo"

type apiResponse struct {
	OK    bool               `json:"ok"`
	Error string             `json:"error,omitempty"`
	State *demo.SessionState `json:"state,omitempty"`
	Grid  *gridResponse      `json:"grid,omitempty"`
}
