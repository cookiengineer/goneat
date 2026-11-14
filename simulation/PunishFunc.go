package simulation

import "github.com/cookiengineer/goneat/agent"

// PunishFunc mirrors RewardFunc for negative feedback.
type PunishFunc func(step *StepContext, agent *agent.Agent) (delta float64, training *agent.Training)
