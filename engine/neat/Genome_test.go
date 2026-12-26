package neat

import "encoding/json"
import "math"
import "testing"

func TestSpeciesStagnationTracksHistoricalBest(t *testing.T) {

	options := DefaultOptions(2, 1)
	options.StagnationLimit = 2
	population := &Population{options: options}

	species := &Species{BestFitness: math.Inf(-1), Members: []*Genome{{Fitness: 1}}}
	population.species = []*Species{species}
	population.updateSpeciesStatistics()
	if species.BestFitness != 1 || species.Staleness != 0 || species.Stagnant != false {
		t.Fatalf("first observation: best=%v staleness=%d stagnant=%v", species.BestFitness, species.Staleness, species.Stagnant)
	}

	species.Members = []*Genome{{Fitness: 1}}
	population.updateSpeciesStatistics()
	species.Members = []*Genome{{Fitness: 1}}
	population.updateSpeciesStatistics()
	if species.Staleness != 2 || species.Stagnant != true {
		t.Fatalf("plateau should stagnate at limit: staleness=%d stagnant=%v", species.Staleness, species.Stagnant)
	}

	species.Members = []*Genome{{Fitness: 2}}
	population.updateSpeciesStatistics()
	if species.BestFitness != 2 || species.Staleness != 0 || species.Stagnant != false {
		t.Fatalf("improvement should reset stagnation: best=%v staleness=%d stagnant=%v", species.BestFitness, species.Staleness, species.Stagnant)
	}

	// Negative fitness uses the same historical-best rule.
	negative := &Species{BestFitness: math.Inf(-1), Members: []*Genome{{Fitness: -5}}}
	population.species = []*Species{negative}
	population.updateSpeciesStatistics()
	negative.Members = []*Genome{{Fitness: -6}}
	population.updateSpeciesStatistics()
	if negative.Staleness != 1 || negative.BestFitness != -5 {
		t.Fatalf("negative fitness plateau: best=%v staleness=%d", negative.BestFitness, negative.Staleness)
	}
	negative.Members = []*Genome{{Fitness: -4}}
	population.updateSpeciesStatistics()
	if negative.Staleness != 0 || negative.BestFitness != -4 {
		t.Fatalf("negative fitness improvement: best=%v staleness=%d", negative.BestFitness, negative.Staleness)
	}

}

func TestBreakCyclesPreservesUnrelatedConnections(t *testing.T) {

	genome := &Genome{
		Nodes: []NodeGene{
			{ID: 0, Type: NodeInput, Activation: ActivationLinear},
			{ID: 1, Type: NodeInput, Activation: ActivationLinear},
			{ID: 2, Type: NodeOutput, Activation: ActivationSigmoid},
			{ID: 3, Type: NodeHidden, Activation: ActivationLinear},
			{ID: 4, Type: NodeHidden, Activation: ActivationLinear},
		},
		Connections: []ConnectionGene{
			{Innovation: 1, In: 3, Out: 4, Weight: 1, Enabled: true},
			{Innovation: 2, In: 4, Out: 3, Weight: 1, Enabled: true},
			{Innovation: 10, In: 0, Out: 2, Weight: 1, Enabled: true},
			{Innovation: 11, In: 1, Out: 2, Weight: 1, Enabled: true},
			{Innovation: 12, In: 0, Out: 3, Weight: 1, Enabled: true},
		},
	}

	removed := BreakCycles(genome)
	if removed != 1 {
		t.Fatalf("removed %d connections, want 1", removed)
	}
	for _, innovation := range []int{10, 11, 12} {
		if genome.ConnectionIndex(innovation) < 0 {
			t.Fatalf("unrelated connection %d was removed", innovation)
		}
	}
	if genome.ConnectionIndex(1) < 0 {
		t.Fatalf("cycle edge 1 should be preserved when newer cycle edge 2 breaks the cycle")
	}
	if genome.ConnectionIndex(2) >= 0 {
		t.Fatalf("newest cycle edge 2 should be removed")
	}
	if _, err := NewNetwork(genome); err != nil {
		t.Fatalf("result is not evaluable: %v", err)
	}

}

func TestAddNodeStructuralHomologyAcrossGenomes(t *testing.T) {

	tracker := NewInnovationTracker(2, 1)
	options := DefaultOptions(2, 1)
	a := NewGenome(2, 1, tracker, newTestRand(100))
	b := a.Clone()
	tracker_a := tracker
	tracker_b := NewInnovationTracker(2, 1)
	tracker_b.UnmarshalState(tracker_a.MarshalState())

	if AddNode(a, tracker_a, options, newTestRand(101)) != true || AddNode(b, tracker_b, options, newTestRand(101)) != true {
		t.Fatalf("AddNode failed")
	}
	a_node := a.HiddenIDs()[0]
	b_node := b.HiddenIDs()[0]
	if a_node != b_node {
		t.Fatalf("same split created different node IDs: %d vs %d", a_node, b_node)
	}
	for _, connection := range a.Connections {
		if connection.In == a_node || connection.Out == a_node {

			index := b.ConnectionIndex(connection.Innovation)
			if index < 0 {
				t.Fatalf("connection innovation %d not homologous in second genome", connection.Innovation)
			}
			if b.Connections[index].In != connection.In || b.Connections[index].Out != connection.Out {
				t.Fatalf("homologous innovation has different endpoints")
			}

		}
	}

}

func TestSpeciesFitnessSharingUsesSpeciesTotal(t *testing.T) {

	options := xorOptions()
	options.PopulationSize = 4
	options.Phases = defaultPhaseOptions()
	population, err := NewPopulation(options)
	if err != nil {
		t.Fatalf("NewPopulation: %v", err)
	}
	genomes := population.Genomes()
	for _, genome := range genomes {
		genome.Fitness = 1
	}
	small := &Species{ID: 1, Members: []*Genome{genomes[0]}, BestFitness: math.Inf(-1)}
	large := &Species{ID: 2, Members: []*Genome{genomes[1], genomes[2], genomes[3]}, BestFitness: math.Inf(-1)}
	population.species = []*Species{small, large}
	if err := population.reproduce(); err != nil {
		t.Fatalf("reproduce: %v", err)
	}
	if small.AdjustedFitness != 1 || large.AdjustedFitness != 1 {
		t.Fatalf("adjusted fitness values: %v and %v, want 1 and 1", small.AdjustedFitness, large.AdjustedFitness)
	}
	if small.OffspringCount != 2 || large.OffspringCount != 2 {
		t.Fatalf("offspring allocation: %d and %d, want 2 and 2", small.OffspringCount, large.OffspringCount)
	}

}

func TestCrossoverPaperDisabledRuleAndFitnessTie(t *testing.T) {

	tracker := NewInnovationTracker(2, 1)
	parent_a := NewGenome(2, 1, tracker, newTestRand(1))
	parent_b := NewGenome(2, 1, tracker, newTestRand(2))
	parent_a.Fitness = 1
	parent_b.Fitness = 1
	parent_a.Connections[0].Enabled = false
	parent_b.Connections[0].Enabled = true

	enabled := 0
	trials := 1000
	for seed := int64(0); seed < int64(trials); seed++ {

		child := Crossover(parent_a, parent_b, newTestRand(seed))
		index := child.ConnectionIndex(parent_a.Connections[0].Innovation)
		if index < 0 {
			t.Fatalf("matching gene missing")
		}
		if child.Connections[index].Enabled == true {
			enabled++
		}

	}
	rate := float64(enabled) / float64(trials)
	if rate < 0.20 || rate > 0.30 {
		t.Fatalf("reenable rate %.3f, want approximately 0.25", rate)
	}

	extra := ConnectionGene{Innovation: 500, In: 2, Out: 3, Weight: 1, Enabled: true}
	parent_a.Connections = append(parent_a.Connections, extra)
	included := 0
	for seed := int64(0); seed < int64(trials); seed++ {

		child := Crossover(parent_a, parent_b, newTestRand(seed+10000))
		if child.ConnectionIndex(extra.Innovation) >= 0 {
			included++
		}

	}
	tie_rate := float64(included) / float64(trials)
	if tie_rate < 0.4 || tie_rate > 0.6 {
		t.Fatalf("equal-fitness nonmatching gene inclusion rate %.3f, want approximately 0.5", tie_rate)
	}

}

func TestPopulationChildrenHaveSpeciesAndCurrentRepresentative(t *testing.T) {

	options := xorOptions()
	options.PopulationSize = 12
	options.StagnationLimit = 0
	population, err := NewPopulation(options)
	if err != nil {
		t.Fatalf("NewPopulation: %v", err)
	}
	for generation := 0; generation < 4; generation++ {
		if _, err := population.Epoch(EvaluatorFunc(xorEvaluator), nil); err != nil {
			t.Fatalf("Epoch: %v", err)
		}
	}
	for _, species := range population.Species() {

		if len(species.Members) == 0 {
			continue
		}
		member_ids := make(map[int]bool)
		for _, member := range species.Members {

			member_ids[member.ID] = true
			if member.SpeciesID != species.ID {
				t.Fatalf("genome %d species ID %d, want %d", member.ID, member.SpeciesID, species.ID)
			}

		}
		if species.Representative == nil || member_ids[species.Representative.ID] != true {
			t.Fatalf("species %d representative is not a current member", species.ID)
		}

	}

}

func TestElitismCopiesRequestedCount(t *testing.T) {

	options := xorOptions()
	options.PopulationSize = 4
	options.Elitism = 2
	options.WeightPerturbRate = 0
	options.WeightResetRate = 0
	options.AddLinkRate = 0
	options.AddNodeRate = 0
	options.ToggleEnableRate = 0
	population, err := NewPopulation(options)
	if err != nil {
		t.Fatalf("NewPopulation: %v", err)
	}
	genomes := population.Genomes()
	for index, genome := range genomes {
		genome.Fitness = float64(index)
	}
	species := &Species{ID: 1, Members: genomes, OffspringCount: 4}
	children := population.breedSpecies(species)
	if len(children) != 4 {
		t.Fatalf("children = %d, want 4", len(children))
	}
	// Members were sorted descending, so the two elites must match the top two.
	species.sortByFitness()
	for index := 0; index < 2; index++ {

		if len(children[index].WeightVector()) != len(genomes[index].WeightVector()) {
			t.Fatalf("elite %d size mismatch", index)
		}
		left := children[index].WeightVector()
		right := genomes[index].WeightVector()
		for weight_index := range left {
			if left[weight_index] != right[weight_index] {
				t.Fatalf("elite %d differs from top member %d", index, index)
			}
		}

	}

}

func TestPopulationPhaseSnapshotResumeWithTrainer(t *testing.T) {

	build_options := func(calls *int) Options {

		options := xorOptions()
		options.PopulationSize = 8
		options.Seed = 77
		options.Phases = PhaseOptions{
			Enabled:         true,
			Schedule:        []Phase{PhaseDefault, PhaseBackprop},
			Duration:        1,
			TrainIterations: 1,
		}
		options.Phases.Trainer = PhaseTrainerFunc(func(genome *Genome, iterations int) error {

			*calls++
			for index := range genome.Connections {
				genome.Connections[index].Weight += 0.001
			}
			return nil

		})
		return options

	}

	original_calls := 0
	original, err := NewPopulation(build_options(&original_calls))
	if err != nil {
		t.Fatalf("NewPopulation: %v", err)
	}
	if _, err := original.Epoch(EvaluatorFunc(xorEvaluator), nil); err != nil {
		t.Fatalf("Epoch: %v", err)
	}
	if original.Phase() != PhaseBackprop {
		t.Fatalf("phase = %v, want backprop", original.Phase())
	}
	snapshot, err := original.Encode()
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	restored, err := ParsePopulation(snapshot)
	if err != nil {
		t.Fatalf("ParsePopulation: %v", err)
	}
	if restored.Phase() != original.Phase() {
		t.Fatalf("restored phase = %v, want %v", restored.Phase(), original.Phase())
	}
	restored_calls := 0
	restored.SetPhaseTrainer(PhaseTrainerFunc(func(genome *Genome, iterations int) error {

		restored_calls++
		for index := range genome.Connections {
			genome.Connections[index].Weight += 0.001
		}
		return nil

	}))
	original_before := original_calls
	for generation := 0; generation < 3; generation++ {

		if _, err := original.Epoch(EvaluatorFunc(xorEvaluator), nil); err != nil {
			t.Fatalf("original epoch: %v", err)
		}
		if _, err := restored.Epoch(EvaluatorFunc(xorEvaluator), nil); err != nil {
			t.Fatalf("restored epoch: %v", err)
		}

	}
	original_json, _ := json.Marshal(original.Genomes())
	restored_json, _ := json.Marshal(restored.Genomes())
	if string(original_json) != string(restored_json) {
		t.Fatalf("restored phased run diverged")
	}
	if original.Phase() != restored.Phase() {
		t.Fatalf("phase after resume diverged: %v vs %v", original.Phase(), restored.Phase())
	}
	if original_calls-original_before != restored_calls {
		t.Fatalf("trainer calls diverged: original %d restored %d", original_calls-original_before, restored_calls)
	}

}

func TestDisabledPhaseScheduleStaysInMode(t *testing.T) {

	controller := newPhaseController(PhaseOptions{
		Enabled:  false,
		Mode:     PhaseBackprop,
		Schedule: []Phase{PhaseDefault, PhasePrune},
	})
	if controller.current() != PhaseBackprop {
		t.Fatalf("phase = %v, want backprop", controller.current())
	}
	controller.observe(1)
	if controller.current() != PhaseBackprop {
		t.Fatalf("disabled schedule advanced to %v", controller.current())
	}

}

func TestOptionsValidateRejectsInvalidValues(t *testing.T) {

	base := DefaultOptions(2, 1)
	invalid := []Options{}
	options := base
	options.AddLinkRate = 2
	invalid = append(invalid, options)
	options = base
	options.SurvivalRate = 0
	invalid = append(invalid, options)
	options = base
	options.WeightPerturbPower = -1
	invalid = append(invalid, options)
	options = base
	options.Phases = PhaseOptions{Mode: Phase(99)}
	invalid = append(invalid, options)
	options = base
	options.CompatibilityThreshold = -1
	invalid = append(invalid, options)
	for index, candidate := range invalid {
		if err := candidate.Validate(); err == nil {
			t.Fatalf("invalid option case %d was accepted", index)
		}
	}

}

func TestPopulationSolvesXORAcrossSeeds(t *testing.T) {

	patterns := [][3]float64{{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}}
	solved := func(genome *Genome) bool {

		network, err := NewNetwork(genome)
		if err != nil {
			return false
		}
		outputs := make([]float64, 1)
		for _, pattern := range patterns {

			if err := network.Activate([]float64{pattern[0], pattern[1]}, outputs); err != nil {
				return false
			}
			if (outputs[0] >= 0.5) != (pattern[2] == 1) {
				return false
			}

		}
		return true

	}
	for _, seed := range []int64{1, 2, 3} {

		options := xorOptions()
		options.PopulationSize = 60
		options.Seed = seed
		population, err := NewPopulation(options)
		if err != nil {
			t.Fatalf("seed %d NewPopulation: %v", seed, err)
		}
		found := false
		for generation := 0; generation < 400; generation++ {

			if _, err := population.Epoch(EvaluatorFunc(xorEvaluator), nil); err != nil {
				t.Fatalf("seed %d epoch: %v", seed, err)
			}
			if solved(population.BestGenome()) == true {

				found = true
				break

			}

		}
		if found != true {
			t.Fatalf("seed %d did not solve XOR in 400 generations", seed)
		}

	}

}
