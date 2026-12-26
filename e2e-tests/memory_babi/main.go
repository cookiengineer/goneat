// Command memory_babi is the native smoke harness for the interactive bAbI-style
// story demo. It trains the same demo session without WebAssembly and runs a
// short statement/question story through the trained memory controller.
package main

import demo "github.com/cookiengineer/goneat/examples/memory_babi/demo"
import "flag"
import "fmt"
import "log"

func main() {

	seed := flag.Int64("seed", demo.DefaultConfig().Seed, "random seed")
	epochs := flag.Int("epochs", demo.DefaultConfig().Epochs, "training epochs")
	retrain := flag.Bool("train", false, "train from scratch instead of loading the embedded checkpoint")
	write_checkpoint := flag.String("write-checkpoint", "", "write the trained checkpoint JSON to this path")
	flag.Parse()

	config := demo.DefaultConfig()
	config.Seed = *seed
	config.Epochs = *epochs
	config.Pretrained = *retrain == false
	session, err := demo.NewSession(config)
	if err != nil {
		log.Fatal(err)
	}
	if *retrain == true || *write_checkpoint != "" {
		if err := session.Train(config.Epochs); err != nil {
			log.Fatal(err)
		}
	}
	if *write_checkpoint != "" {
		if err := session.SaveCheckpoint(*write_checkpoint); err != nil {
			log.Fatal(err)
		}
	}
	for _, sentence := range []string{
		"Mary went to the kitchen.",
		"John is in the garden.",
		"Mary moved to the office.",
		"Where is Mary?",
	} {
		if err := session.Submit(sentence); err != nil {
			log.Fatal(err)
		}
	}
	state := session.State()
	last := state.History[len(state.History)-1]
	answer := last.Answer
	fmt.Printf("seed=%d epochs=%d loss=%.4f train_accuracy=%.3f eval_accuracy=%.3f nodes=%d connections=%d story_turns=%d",
		config.Seed,
		state.Stats.Epochs,
		state.Stats.Loss,
		state.Stats.TrainAccuracy,
		state.Stats.EvalAccuracy,
		state.Stats.Nodes,
		state.Stats.Connections,
		len(state.History),
	)
	if answer != nil {
		fmt.Printf(" answer=%s confidence=%.3f truth=%s correct=%v",
			answer.PredictedName,
			answer.Confidence,
			answer.TruthName,
			answer.Correct,
		)
	}
	fmt.Println()

}
