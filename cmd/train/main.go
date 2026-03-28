package main

import (
	"autograd/internal/checkpoint"
	"autograd/internal/model"
	"autograd/internal/training"
	"autograd/internal/value"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"time"
)

const checkpointPath = "weights.json"
const mergeCount = 650
const trainingIterations = 3000000
const telemetryInterval = 1000

func topoSort(node *value.Value, stack *[]*value.Value, visited map[*value.Value]bool) {
	if visited[node] {
		return
	}

	visited[node] = true
	for _, parent := range node.Parents {
		if !visited[parent] {
			topoSort(parent, stack, visited)
		}
	}

	*stack = append(*stack, node)
}

func main() {
	options, err := parseTrainOptions(os.Args[1:])
	if err != nil {
		panic(err)
	}

	profiler, err := startProfiling(options.profile)
	if err != nil {
		panic(err)
	}
	defer func() {
		if err := profiler.stop(); err != nil {
			panic(err)
		}
	}()

	cfg := model.DefaultConfig()
	tok := model.BuildTokenizer(training.TRAINING_SENTENCES, mergeCount)
	runtime := model.NewForTraining(cfg, tok)

	fmt.Printf("vocab_size: %d\n", len(tok.Vocabulary()))

	avgLoss := 0.0
	avgTokens := 0
	start := time.Now()
	stack := make([]*value.Value, 0, 1024)
	visited := make(map[*value.Value]bool, 1024)

	for i := range options.iterations {
		sentence := training.TRAINING_SENTENCES[i%len(training.TRAINING_SENTENCES)]
		runes := []rune(sentence)
		maxWindow := min(len(runes)-1, cfg.TrainingWindow)
		windowSize := rand.IntN(maxWindow-2) + 2
		strideMax := len(runes) - 1 - windowSize
		stride := 0
		if strideMax > 0 {
			stride = rand.IntN(strideMax)
		}
		chunk := string(runes[stride : stride+windowSize])
		tokens := tok.Encode(strings.ToLower(chunk))
		avgTokens += len(tokens)
		if len(tokens) < 2 {
			continue
		}
		subSentence := tokens[:len(tokens)-1]
		targets := tokens[1:]
		logits := runtime.Logits(subSentence)
		losses := value.CrossEntropyLogits(logits, targets)
		loss := value.Mean(losses)
		loss.Grad.Set(0, 0, 1)

		stack = stack[:0]
		clear(visited)
		topoSort(loss, &stack, visited)
		for _, v := range slices.Backward(stack) {
			if v.Backprop != nil {
				v.Backprop()
			}
		}

		runtime.MLP.UpdateWeights(model.LearningRate(i, options.iterations))
		if i%telemetryInterval == 0 && i > 0 {
			elapsed := time.Since(start)
			fmt.Printf("error: %f, iter: %d, time/iter: %s, tokens/iter: %d, tok/s: %d\n", avgLoss/telemetryInterval, i, elapsed/telemetryInterval, avgTokens/telemetryInterval, avgTokens/int(elapsed.Seconds()))
			avgLoss = 0
			avgTokens = 0
			start = time.Now()
		} else {
			avgLoss += loss.Data.Get(0, 0)
		}

		if i%250000 == 0 && i > 0 {
			checkpoint.Save(fmt.Sprintf("weights_iter_%d.json", i), runtime.Checkpoint())
		}
	}

	if err := checkpoint.Save(checkpointPath, runtime.Checkpoint()); err != nil {
		panic(err)
	}

	fmt.Printf("saved checkpoint to %s\n", checkpointPath)
}
