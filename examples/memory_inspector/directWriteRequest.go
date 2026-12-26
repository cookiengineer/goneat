//go:build js && wasm

package main

type directWriteRequest struct {
	Key        []float64 `json:"key"`
	Value      []float64 `json:"value"`
	Strength   float64   `json:"strength"`
	Addressing string    `json:"addressing"`
	Overwrite  bool      `json:"overwrite"`
}
