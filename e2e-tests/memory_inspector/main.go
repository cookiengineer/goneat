// Command memory_inspector is the native smoke harness for the browser
// learned-memory inspector. It trains the same session without WebAssembly.
package main

import demo "github.com/cookiengineer/goneat/examples/memory_inspector/demo"
import "flag"
import "fmt"
import "log"

func main() {

	seed := flag.Int64("seed", int64(1), "random seed")
	epochs := flag.Int("epochs", 80, "training epochs")
	trace_episode := flag.Int("trace", 0, "episode used for the learned memory baseline")
	flag.Parse()

	config := demo.DefaultConfig()
	config.Seed = *seed
	config.Epochs = *epochs
	config.TraceEpisode = *trace_episode
	session, err := demo.NewSession(config)
	if err != nil {
		log.Fatal(err)
	}
	if err := session.Train(config.Epochs); err != nil {
		log.Fatal(err)
	}
	state := session.State()
	fmt.Printf("seed=%d epochs=%d accuracy=%.3f loss=%.4f nodes=%d connections=%d cppn_nodes=%d cppn_connections=%d\n",
		config.Seed,
		state.Stats.Epochs,
		state.Stats.Accuracy,
		state.Stats.Loss,
		state.Stats.Nodes,
		state.Stats.Connections,
		state.Stats.CPPNNodes,
		state.Stats.CPPNLinks,
	)

}
