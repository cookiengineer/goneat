package benchmarks

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"

// CartPole is the classic single-pole balancing control task. State is
// [x, x_dot, theta, theta_dot]; the network outputs a binary push direction.
// A genome must balance every one of a fixed set of perturbed initial states,
// so a lucky constant policy cannot pass by accident. Fitness is the worst
// number of timesteps balanced across those states.
type CartPole struct {
	maxSteps      int
	initialStates [][4]float64
	samples       []Sample
}

// NewCartPole creates the task with a maximum episode length.
func NewCartPole(max_steps int) *CartPole {

	if max_steps <= 0 {
		max_steps = 500
	}

	return &CartPole{
		maxSteps:      max_steps,
		initialStates: cartPoleInitialStates(),
		samples:       generateCartPoleSamples(cartTrainingSamples),
	}

}

// Name implements Task.
func (c *CartPole) Name() string { return "cartpole" }

// InputCount implements Task.
func (c *CartPole) InputCount() int { return 4 }

// OutputCount implements Task.
func (c *CartPole) OutputCount() int { return 1 }

// Evaluate implements Task.
func (c *CartPole) Evaluate(genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		worst, balance_err := c.worstBalance(network)

		if balance_err == nil {
			return float64(worst), nil
		} else {
			return 0, balance_err
		}

	} else {
		return 0, err
	}

}

// worstBalance returns the fewest timesteps balanced across every initial
// state, which is the fitness a genome has to improve.
func (c *CartPole) worstBalance(network *neat.Network) (int, error) {

	worst := c.maxSteps

	for _, initial := range c.initialStates {

		steps, err := c.balance(network, initial)

		if err == nil {

			if steps < worst {
				worst = steps
			}

		} else {
			return 0, err
		}

	}

	return worst, nil

}

func (c *CartPole) balance(network *neat.Network, initial [4]float64) (int, error) {

	outputs := make([]float64, 1)
	state := initial

	for step := 0; step < c.maxSteps; step++ {

		activate_err := network.Activate(state[:], outputs)

		if activate_err == nil {

			action := 0

			if outputs[0] >= 0.5 {
				action = 1
			}

			state = stepCartPole(state, action)

			if cartPoleFailed(state) == true {
				return step + 1, nil
			}

		} else {
			return 0, activate_err
		}

	}

	return c.maxSteps, nil

}

// Solved implements Task.
func (c *CartPole) Solved(genome *neat.Genome) bool {

	fitness, err := c.Evaluate(genome)

	if err == nil {
		return fitness >= float64(c.maxSteps)
	} else {
		return false
	}

}

// Trainer implements Task. There is no ground-truth action in CartPole, so the
// gradient phase imitates a hand-coded balancing heuristic: this is the
// "translate it yourself" signal that gets the search out of a plateau.
func (c *CartPole) Trainer() neat.PhaseTrainer {
	return &SupervisedTrainer{
		Optimizer:   func() backprop.Optimizer { return backprop.NewSGD(0.05, 0.9) },
		WeightRange: 10,
		Samples:     c.samples,
	}
}
