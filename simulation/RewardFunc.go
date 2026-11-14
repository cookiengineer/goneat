package simulation

import "github.com/cookiengineer/goneat/agent"

// RewardFunc is a user-supplied callback invoked once per agent per tick. It
// returns a fitness delta and, optionally, a supervised training sample in the
// normalized world. Returning a zero delta and nil training is a no-op.
type RewardFunc func(step *StepContext, agent *agent.Agent) (delta float64, training *agent.Training)
