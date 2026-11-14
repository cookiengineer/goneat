package simulation

import "github.com/cookiengineer/goneat/agent"

// applyFeedback invokes the user callbacks for every agent in order.
func applyFeedback(step *StepContext, agents []*agent.Agent, config RunConfig) error {

	var feedback_err error
	for _, current := range agents {

		if feedback_err == nil {
			feedback_err = applyAgentFeedback(step, current, config)
		}

	}

	if feedback_err == nil {
		return nil
	} else {
		return feedback_err
	}

}
