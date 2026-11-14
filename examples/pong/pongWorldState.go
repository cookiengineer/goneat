package main

import "github.com/cookiengineer/goneat/engine/random"

type pongWorldState struct {
	AgentCount int             `json:"agent_count"`
	MaxTicks   int             `json:"max_ticks"`
	Ticks      int             `json:"ticks"`
	Lanes      []pongLaneState `json:"lanes"`
	RNG        *random.Rand    `json:"rng"`
}
