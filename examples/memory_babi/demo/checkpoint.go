package memorybabi

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"

	"github.com/cookiengineer/goneat/engine/memory"
)

const checkpointVersion = 1

// Checkpoint stores the trained controller connection weights and projector
// parameters plus the metrics recorded at training time.
type Checkpoint struct {
	Version           int       `json:"version"`
	Seed              int64     `json:"seed"`
	Epochs            int       `json:"epochs"`
	Loss              float64   `json:"loss"`
	TrainAccuracy     float64   `json:"train_accuracy"`
	EvalAccuracy      float64   `json:"eval_accuracy"`
	ConnectionWeights []float64 `json:"connection_weights"`
	ProjectorWeights  []float64 `json:"projector_weights"`
	ProjectorBias     []float64 `json:"projector_bias"`
	ProjectorScale    []float64 `json:"projector_scale,omitempty"`
	ProjectorBeta     []float64 `json:"projector_beta,omitempty"`
}

// Checkpoint captures the current trained parameters.
func (s *Session) Checkpoint() (Checkpoint, error) {

	projector, ok := s.ctrl.Projection().(*memory.Projector)
	if !ok {
		return Checkpoint{}, errors.New("memory_babi: checkpoint requires a dense projector")
	}
	checkpoint := Checkpoint{
		Version:           checkpointVersion,
		Seed:              s.config.Seed,
		Epochs:            s.epochs,
		Loss:              s.loss,
		TrainAccuracy:     s.trainAccuracy,
		EvalAccuracy:      s.evalAccuracy,
		ConnectionWeights: make([]float64, len(s.genome.Connections)),
		ProjectorWeights:  append([]float64(nil), projector.Weights...),
		ProjectorBias:     append([]float64(nil), projector.Bias...),
	}
	for index, connection := range s.genome.Connections {
		checkpoint.ConnectionWeights[index] = connection.Weight
	}
	if projector.UseLayerNorm == true {
		checkpoint.ProjectorScale = append([]float64(nil), projector.Scale...)
		checkpoint.ProjectorBeta = append([]float64(nil), projector.Beta...)
	}
	return checkpoint, nil

}

func finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

// ApplyCheckpoint validates a checkpoint against the deterministic topology and
// loads its parameters and recorded metrics.
func (s *Session) ApplyCheckpoint(checkpoint Checkpoint) error {

	if checkpoint.Version != checkpointVersion {
		return fmt.Errorf("memory_babi: unsupported checkpoint version %d", checkpoint.Version)
	}
	if checkpoint.Seed != s.config.Seed {
		return fmt.Errorf("memory_babi: checkpoint seed %d does not match config seed %d", checkpoint.Seed, s.config.Seed)
	}
	if len(checkpoint.ConnectionWeights) != len(s.genome.Connections) {
		return fmt.Errorf("memory_babi: checkpoint has %d connection weights, want %d", len(checkpoint.ConnectionWeights), len(s.genome.Connections))
	}
	projector, ok := s.ctrl.Projection().(*memory.Projector)
	if !ok {
		return errors.New("memory_babi: checkpoint requires a dense projector")
	}
	if len(checkpoint.ProjectorWeights) != len(projector.Weights) ||
		len(checkpoint.ProjectorBias) != len(projector.Bias) {
		return errors.New("memory_babi: checkpoint projector dimensions do not match")
	}
	for index, weight := range checkpoint.ConnectionWeights {
		if finite(weight) != true {
			return fmt.Errorf("memory_babi: non-finite connection weight at index %d", index)
		}
		s.genome.Connections[index].Weight = weight
	}
	copy(projector.Weights, checkpoint.ProjectorWeights)
	copy(projector.Bias, checkpoint.ProjectorBias)
	if projector.UseLayerNorm == true {
		if len(checkpoint.ProjectorScale) != len(projector.Scale) ||
			len(checkpoint.ProjectorBeta) != len(projector.Beta) {
			return errors.New("memory_babi: checkpoint layer norm dimensions do not match")
		}
		copy(projector.Scale, checkpoint.ProjectorScale)
		copy(projector.Beta, checkpoint.ProjectorBeta)
	}
	if finite(checkpoint.Loss) != true {
		return errors.New("memory_babi: non-finite checkpoint loss")
	}
	s.epochs = checkpoint.Epochs
	s.loss = checkpoint.Loss
	s.trainAccuracy = checkpoint.TrainAccuracy
	s.evalAccuracy = checkpoint.EvalAccuracy
	return s.resetStoryState()

}

// SaveCheckpoint writes a checkpoint as indented JSON.
func (s *Session) SaveCheckpoint(path string) error {

	checkpoint, err := s.Checkpoint()
	if err != nil {
		return err
	}
	payload, err := json.MarshalIndent(checkpoint, "", "  ")
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	return os.WriteFile(path, payload, 0o644)

}

// LoadCheckpoint decodes checkpoint JSON bytes.
func LoadCheckpoint(data []byte) (Checkpoint, error) {
	var checkpoint Checkpoint
	if err := json.Unmarshal(data, &checkpoint); err != nil {
		return Checkpoint{}, err
	}
	return checkpoint, nil
}
