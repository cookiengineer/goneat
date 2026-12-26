//go:build js && wasm

package main

type directReadRequest struct {
	Key      []float64 `json:"key"`
	Strength float64   `json:"strength"`
}
