// Package adapter translates arbitrary program state into the normalized
// "NEAT world" and back.
//
// Every value a neural network observes is expressed as one or more float64
// values in [-1, 1]. Every value a network controls is written back as one or
// more float64 values in [-1, 1]. Adapters implement either Sensor (read
// side), Control (write side), or both.
package adapter
