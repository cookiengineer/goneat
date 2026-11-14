package simulation

import "github.com/cookiengineer/goneat/agent"

func applyAgentFeedback(step *StepContext, current *agent.Agent, config RunConfig) error {

	var feedback_err error
	if config.Reward != nil {

		delta, training := config.Reward(step, current)
		if delta != 0 || training != nil {
			feedback_err = current.Reward(delta, training)
		}

	}

	if feedback_err == nil && config.Punish != nil {

		delta, training := config.Punish(step, current)
		if delta != 0 || training != nil {
			feedback_err = current.Punish(delta, training)
		}

	}

	return feedback_err

}
