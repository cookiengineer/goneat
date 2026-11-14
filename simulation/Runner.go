package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

// Runner drives the lock-step loop between a World and a set of Agents. Two
// implementations are provided: InlineRunner (sequential, deterministic
// reference) and ChannelRunner (one goroutine per agent).
type Runner interface {
	Name() string
	Run(ctx context.Context, world World, agents []*agent.Agent, config RunConfig) error
}
