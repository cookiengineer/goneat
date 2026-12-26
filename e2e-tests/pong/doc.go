// Package main implements a headless Pong environment for goneat.
//
// The world hosts N independent 1-v-1 lanes. Every agent controls the left
// ("good") paddle of its own lane through one normalized control value and
// observes the ball and its own paddle through five normalized sensor values.
// A scripted opponent controls the right paddle. This keeps every agent
// independent, so an entire population can train in parallel inside one world.
package main
