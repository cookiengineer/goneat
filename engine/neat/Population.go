package neat

import "github.com/cookiengineer/goneat/engine/random"
import "encoding/json"
import "errors"
import "fmt"
import "math"
import "sort"

// Population owns a set of genomes, their species, the innovation tracker and
// the random source. All stochastic decisions flow through its RNG, so a
// serialized population resumes deterministically.
type Population struct {
	options Options

	genomes       []*Genome
	species       []*Species
	tracker       *InnovationTracker
	rng           *random.Rand
	phases        *phaseController
	generation    int
	nextGenomeID  int
	nextSpeciesID int
	bestEver      *Genome
	evaluations   int
}

// MarshalJSON serializes the population, including RNG and innovation state,
// so it can be resumed exactly.
func (p *Population) MarshalJSON() ([]byte, error) {

	rng, err := json.Marshal(p.rng)
	if err == nil {

		state := populationState{
			Format:        populationFormat,
			Version:       populationVersion,
			Options:       p.options,
			Generation:    p.generation,
			NextGenomeID:  p.nextGenomeID,
			NextSpeciesID: p.nextSpeciesID,
			Evaluations:   p.evaluations,
			Tracker:       p.tracker.MarshalState(),
			RNG:           rng,
			Genomes:       p.genomes,
			BestEver:      p.bestEver,
			Phase:         p.phases.MarshalState(),
		}
		for _, species := range p.species {

			entry := speciesState{
				ID:             species.ID,
				BestFitness:    species.BestFitness,
				AverageFitness: species.AverageFitness,
				Staleness:      species.Staleness,
			}
			if species.Representative != nil {
				entry.RepresentativeID = species.Representative.ID
			}
			for _, member := range species.Members {
				entry.MemberIDs = append(entry.MemberIDs, member.ID)
			}
			state.Species = append(state.Species, entry)

		}

		return json.Marshal(state)

	} else {
		return nil, fmt.Errorf("Population.MarshalJSON: Marshal rng: %s", err.Error())
	}

}

// NewPopulation creates an initial population from the options.
func NewPopulation(options Options) (*Population, error) {

	if err := options.Validate(); err == nil {

		population := &Population{
			options:       options,
			tracker:       NewInnovationTracker(options.InputCount, options.OutputCount),
			rng:           random.New(options.Seed),
			phases:        newPhaseController(options.Phases),
			nextGenomeID:  1,
			nextSpeciesID: 1,
		}

		for i := 0; i < options.PopulationSize; i++ {

			genome := NewSeededGenome(options, population.tracker, population.rng)
			genome.ID = population.takeGenomeID()
			genome.Generation = 0
			population.genomes = append(population.genomes, genome)

		}
		population.bestEver = population.genomes[0].Clone()
		population.bestEver.Fitness = math.Inf(-1)
		return population, nil

	} else {
		return nil, err
	}

}

// UnmarshalJSON restores a population previously captured by MarshalJSON.
func (p *Population) UnmarshalJSON(data []byte) error {

	var state populationState
	if err := json.Unmarshal(data, &state); err == nil {

		if state.Format == populationFormat {

			if state.Version == populationVersion {

				if err := state.Options.Validate(); err == nil {

					p.options = state.Options
					p.generation = state.Generation
					p.nextGenomeID = state.NextGenomeID
					p.nextSpeciesID = state.NextSpeciesID
					p.evaluations = state.Evaluations
					p.phases = newPhaseController(state.Options.Phases)
					if state.Phase != nil {
						p.phases.UnmarshalState(*state.Phase)
					}
					p.tracker = NewInnovationTracker(state.Options.InputCount, state.Options.OutputCount)
					p.tracker.UnmarshalState(state.Tracker)

					p.rng = random.New(0)
					if len(state.RNG) > 0 {
						if err := json.Unmarshal(state.RNG, p.rng); err != nil {
							return fmt.Errorf("Population.UnmarshalJSON: Unmarshal rng: %s", err.Error())
						}
					}

					p.genomes = state.Genomes
					by_id := make(map[int]*Genome, len(p.genomes))
					for _, genome := range p.genomes {
						by_id[genome.ID] = genome
					}

					p.bestEver = state.BestEver
					if p.bestEver == nil && len(p.genomes) > 0 {

						p.bestEver = p.genomes[0].Clone()
						p.bestEver.Fitness = 0

					}

					p.species = p.species[:0]
					for _, entry := range state.Species {

						species := &Species{
							ID:             entry.ID,
							BestFitness:    entry.BestFitness,
							AverageFitness: entry.AverageFitness,
							Staleness:      entry.Staleness,
						}
						if representative, ok := by_id[entry.RepresentativeID]; ok == true {
							species.Representative = representative
						}
						for _, member_id := range entry.MemberIDs {
							if member, ok := by_id[member_id]; ok == true {
								species.Members = append(species.Members, member)
							}
						}
						p.species = append(p.species, species)

					}
					return nil

				} else {
					return err
				}
			} else {
				return fmt.Errorf("Population.UnmarshalJSON: Unsupported population version %d", state.Version)
			}
		} else {
			return fmt.Errorf("Population.UnmarshalJSON: Unexpected population format %q", state.Format)
		}
	} else {
		return fmt.Errorf("Population.UnmarshalJSON: Unmarshal state: %s", err.Error())
	}

}

func (p *Population) takeGenomeID() int {

	id := p.nextGenomeID
	p.nextGenomeID++
	return id

}

// Options returns the population options.
func (p *Population) Options() Options { return p.options }

// SetPhaseTrainer re-injects the callable trainer used by trainable phases.
// Trainers are not serializable, so callers must use this after restoring a
// population snapshot that was created during a trainable phase.
func (p *Population) SetPhaseTrainer(trainer PhaseTrainer) {
	p.options.Phases.Trainer = trainer
}

// Generation returns the current generation index (starting at 1 after the
// first Epoch).
func (p *Population) Generation() int { return p.generation }

// Phase returns the active search phase.
func (p *Population) Phase() Phase { return p.phases.current() }

// Genomes returns the current genomes.
func (p *Population) Genomes() []*Genome { return p.genomes }

// Species returns the current species.
func (p *Population) Species() []*Species { return p.species }

// RNG exposes the random source (used by snapshots and tests).
func (p *Population) RNG() *random.Rand { return p.rng }

// Tracker exposes the innovation tracker.
func (p *Population) Tracker() *InnovationTracker { return p.tracker }

// BestGenome returns a copy of the fittest genome seen so far.
func (p *Population) BestGenome() *Genome {

	if p.bestEver != nil {

		return p.bestEver.Clone()
	} else {
		return nil
	}

}

// Epoch evaluates every genome, speciates, and produces the next generation.
func (p *Population) Epoch(evaluator Evaluator, observer Observer) (GenerationStats, error) {

	if evaluator != nil {

		// NOTE: Evaluation must finish before speciation so every genome carries
		// the fitness used for species statistics and offspring allocation.
		best_fitness := math.Inf(-1)
		total_fitness := 0.0
		var champion *Genome
		for _, genome := range p.genomes {

			fitness, err := evaluator.Evaluate(genome)
			if err == nil {

				genome.Fitness = fitness
				p.evaluations++
				total_fitness += fitness
				if fitness > best_fitness {

					best_fitness = fitness
					champion = genome

				}
				if genome.Fitness > p.bestEver.Fitness {
					p.bestEver = genome.Clone()
				}

			} else {
				return GenerationStats{}, err
			}

		}

		average_fitness := total_fitness / float64(len(p.genomes))

		// NOTE: Speciation resets per-generation membership and refreshes the
		// species fitness statistics.
		p.speciate()
		p.updateSpeciesStatistics()

		// NOTE: The species count is steered before allocation so the offspring
		// budget sees the adjusted compatibility threshold.
		p.adjustCompatibilityThreshold()
		if err := p.reproduce(); err == nil {

			p.generation++
			p.phases.observe(best_fitness)

			stats := GenerationStats{
				Generation:       p.generation,
				SpeciesCount:     len(p.species),
				PopulationSize:   len(p.genomes),
				BestFitness:      best_fitness,
				AverageFitness:   average_fitness,
				TotalEvaluations: p.evaluations,
			}
			if champion != nil {
				stats.ChampionID = champion.ID
			}
			if observer != nil {
				observer.GenerationEvaluated(stats)
			}
			return stats, nil

		} else {
			return GenerationStats{}, err
		}

	} else {
		return GenerationStats{}, errors.New("Population.Epoch: evaluator is nil")
	}

}

// Encode returns the JSON snapshot of the population.
func (p *Population) Encode() ([]byte, error) {
	return json.Marshal(p)
}

// ParsePopulation restores a population from a JSON snapshot.
func ParsePopulation(data []byte) (*Population, error) {

	if len(data) != 0 {

		population := &Population{}
		if err := json.Unmarshal(data, population); err == nil {

			return population, nil
		} else {
			return nil, fmt.Errorf("neat.ParsePopulation: Unmarshal snapshot: %s", err.Error())
		}

	} else {
		return nil, errors.New("neat.ParsePopulation: empty population snapshot")
	}

}

func (p *Population) speciate() {

	for _, species := range p.species {
		species.reset()
	}

	for _, genome := range p.genomes {

		is_placed := false
		for _, species := range p.species {

			if species.Representative != nil {

				distance := CompatibilityDistance(
					genome, species.Representative,
					p.options.CompatibilityExcessCoefficient,
					p.options.CompatibilityDisjointCoefficient,
					p.options.CompatibilityWeightCoefficient,
				)
				if distance < p.options.CompatibilityThreshold {

					species.add(genome)
					is_placed = true
					break

				}

			} else {
				continue
			}

		}
		if is_placed != true {

			species := newSpecies(p.nextSpeciesID, genome)
			p.nextSpeciesID++
			species.add(genome)
			p.species = append(p.species, species)

		}

	}

	kept := p.species[:0]
	for _, species := range p.species {
		if len(species.Members) > 0 {
			kept = append(kept, species)
		}
	}
	p.species = kept

}

func (p *Population) updateSpeciesStatistics() {
	for _, species := range p.species {

		species.sortByFitness()

		total := 0.0
		for _, member := range species.Members {
			total += member.Fitness
		}
		species.AverageFitness = total / float64(len(species.Members))

		current_best := species.Members[0].Fitness
		if current_best > species.BestFitness {

			species.BestFitness = current_best
			species.Staleness = 0

		} else {
			species.Staleness++
		}
		species.Stagnant = p.options.StagnationLimit > 0 && species.Staleness >= p.options.StagnationLimit
		// Keep the representative current so the next generation's
		// compatibility test compares against an actual member of this species.
		species.Representative = species.Members[0]

	}
}

func (p *Population) adjustCompatibilityThreshold() {

	if p.options.TargetSpeciesCount > 0 {

		if len(p.species) < p.options.TargetSpeciesCount {
			p.options.CompatibilityThreshold -= p.options.CompatibilityModifier
		} else if len(p.species) > p.options.TargetSpeciesCount {
			p.options.CompatibilityThreshold += p.options.CompatibilityModifier
		}
		if p.options.CompatibilityThreshold < 0.1 {
			p.options.CompatibilityThreshold = 0.1
		}

	}

}

func (p *Population) reproduce() error {

	// NOTE: Fitness sharing offsets fitness to be positive, then divides by
	// species size so crowded species do not dominate.
	minimum := math.Inf(1)
	for _, genome := range p.genomes {
		if genome.Fitness < minimum {
			minimum = genome.Fitness
		}
	}
	offset := 0.0
	if minimum < 0 {
		offset = -minimum + 1e-9
	}

	for _, species := range p.species {

		size := float64(len(species.Members))
		total := 0.0
		for _, member := range species.Members {
			total += (member.Fitness + offset) / size
		}
		// Species fitness is the sum of member shared fitness (NEAT paper).
		// AverageFitness is kept separately for reporting only.
		species.AdjustedFitness = total

	}

	p.allocateOffspring()

	next := make([]*Genome, 0, p.options.PopulationSize)
	for _, species := range p.species {

		if species.Stagnant != true && species.OffspringCount > 0 {

			children := p.breedSpecies(species)
			next = append(next, children...)
			// NOTE: Keep species pointing at current genomes so snapshots
			// restore cleanly.
			if len(children) > 0 {

				species.Members = children
				if species.Representative == nil || containsGenomeID(children, species.Representative.ID) != true {
					species.Representative = children[0]
				}

			}

		} else {

			species.Members = nil
			species.Representative = nil

		}

	}

	// Guard against allocation shortfalls (e.g. all species stagnant).
	for len(next) < p.options.PopulationSize {

		source := p.bestEver
		if source == nil {
			source = p.genomes[p.rng.Intn(len(p.genomes))]
		}
		child := source.Clone()
		child.ID = p.takeGenomeID()
		child.Generation = p.generation + 1
		child.Fitness = 0
		MutateWithPhase(child, p.tracker, p.options, p.rng, p.phases.current())
		next = append(next, child)

	}
	if len(next) > p.options.PopulationSize {
		next = next[:p.options.PopulationSize]
	}

	p.trainOffspring(next)
	p.genomes = next
	return nil

}

// trainOffspring applies gradient training during trainable phases.
func (p *Population) trainOffspring(genomes []*Genome) {

	if p.phases.current().Trainable() == true {

		trainer := p.options.Phases.Trainer
		if trainer != nil {

			iterations := p.options.Phases.TrainIterations
			if iterations < 1 {
				iterations = 1
			}
			for _, genome := range genomes {
				// NOTE: Trainer errors are intentionally non-fatal; the
				// injected trainer owns reporting.
				_ = trainer.Train(genome, iterations)
			}

		}

	}

}

// allocateOffspring distributes the population budget across non-stagnant
// species using explicit fitness sharing and the largest-remainder method.
func (p *Population) allocateOffspring() {

	total := p.options.PopulationSize

	var eligible []*Species
	for _, species := range p.species {
		if species.Stagnant != true && species.AdjustedFitness > 0 {
			eligible = append(eligible, species)
		}
	}
	if len(eligible) == 0 {
		// Zero-fitness populations still need a valid reproduction path.
		for _, species := range p.species {
			if species.Stagnant != true && len(species.Members) > 0 {
				eligible = append(eligible, species)
			}
		}
	}

	for _, species := range p.species {
		species.OffspringCount = 0
	}

	if len(eligible) > 0 {

		// Give every eligible species at least one slot when possible.
		remaining := total
		if remaining >= len(eligible) {
			for _, species := range eligible {

				species.OffspringCount = 1
				remaining--

			}
		}

		if remaining > 0 {

			total_weight := 0.0
			for _, species := range eligible {
				total_weight += species.AdjustedFitness
			}
			if total_weight > 0 {

				type remainder struct {
					species *Species
					value   float64
				}
				remainders := make([]remainder, 0, len(eligible))
				assigned := 0
				for _, species := range eligible {

					exact := float64(remaining) * species.AdjustedFitness / total_weight
					base := int(math.Floor(exact))
					species.OffspringCount += base
					assigned += base
					remainders = append(remainders, remainder{species: species, value: exact - math.Floor(exact)})

				}
				leftover := remaining - assigned
				sort.SliceStable(remainders, func(i, j int) bool {

					if remainders[i].value != remainders[j].value {

						return remainders[i].value > remainders[j].value
					} else {
						return remainders[i].species.ID < remainders[j].species.ID
					}

				})
				for i := 0; i < leftover; i++ {
					remainders[i%len(remainders)].species.OffspringCount++
				}

			} else {

				for index := 0; remaining > 0; index++ {

					eligible[index%len(eligible)].OffspringCount++
					remaining--

				}

			}

		}

		// Correct any drift caused by rounding so the budget is exact.
		sum := 0
		for _, species := range p.species {
			sum += species.OffspringCount
		}
		for sum != total && len(eligible) > 0 {
			if sum > total {

				worst := eligible[0]
				for _, species := range eligible {
					if species.OffspringCount > worst.OffspringCount {
						worst = species
					}
				}
				if worst.OffspringCount != 0 {

					worst.OffspringCount--
					sum--

				} else {
					break
				}

			} else {

				best := eligible[0]
				for _, species := range eligible {
					if species.AdjustedFitness > best.AdjustedFitness {
						best = species
					}
				}
				best.OffspringCount++
				sum++

			}
		}

	}

}

func (p *Population) breedSpecies(species *Species) []*Genome {

	count := species.OffspringCount
	if count > 0 && len(species.Members) > 0 {

		species.sortByFitness()
		parents_count := int(math.Ceil(float64(len(species.Members)) * p.options.SurvivalRate))
		if parents_count < 2 {
			parents_count = min(2, len(species.Members))
		}
		if parents_count > len(species.Members) {
			parents_count = len(species.Members)
		}
		parents := species.Members[:parents_count]

		children := make([]*Genome, 0, count)
		elite_count := min(p.options.Elitism, count)
		elite_count = min(elite_count, len(species.Members))
		for elite_index := 0; elite_index < elite_count; elite_index++ {

			elite := species.Members[elite_index].Clone()
			elite.ID = p.takeGenomeID()
			elite.Generation = p.generation + 1
			elite.SpeciesID = species.ID
			children = append(children, elite)

		}

		for len(children) < count {

			var child *Genome
			if len(parents) >= 2 {

				mother := parents[p.rng.Intn(len(parents))]
				father := parents[p.rng.Intn(len(parents))]
				child = Crossover(mother, father, p.rng)

			} else {
				child = parents[0].Clone()
			}
			child.ID = p.takeGenomeID()
			child.Generation = p.generation + 1
			child.Fitness = 0
			child.SpeciesID = species.ID
			MutateWithPhase(child, p.tracker, p.options, p.rng, p.phases.current())
			children = append(children, child)

		}
		return children

	} else {
		return nil
	}

}
