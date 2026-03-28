package main

import (
	"autograd/internal/checkpoint"
	"autograd/internal/model"
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

const checkpointPath = "weights.json"
const generationSteps = 100

type inferenceOptions struct {
	greedy         bool
	checkpointPath string
}

func parseInferenceOptions(args []string) (inferenceOptions, error) {
	fs := flag.NewFlagSet("inference", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	greedy := fs.Bool("greedy", false, "use argmax decoding instead of top-k sampling")
	checkpoint := fs.String("checkpoint", checkpointPath, "checkpoint file to load")

	if err := fs.Parse(args); err != nil {
		return inferenceOptions{}, err
	}

	return inferenceOptions{
		greedy:         *greedy,
		checkpointPath: *checkpoint,
	}, nil
}

func main() {
	opts, err := parseInferenceOptions(os.Args[1:])
	if err != nil {
		panic(err)
	}

	file, err := checkpoint.Load(opts.checkpointPath)
	if err != nil {
		panic(err)
	}

	runtime := model.FromCheckpoint(file)
	fmt.Printf("loaded checkpoint from %s (vocab=%d embed_dim=%d hidden=%d)\n", opts.checkpointPath, file.Config.VocabSize, file.Config.EmbedDim, file.Config.HiddenLayer)

	reader := bufio.NewReader(os.Stdin)
	for {
		prompt, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				return
			}
			panic(err)
		}

		prompt = strings.TrimSuffix(prompt, "\n")
		prompt = strings.TrimSuffix(prompt, "\r")
		if prompt == "" {
			continue
		}

		fmt.Println("top next tokens:")
		for _, candidate := range runtime.TopNextTokens(prompt, 10) {
			fmt.Printf("  %q %.4f\n", candidate.Token, candidate.Probability)
		}
		fmt.Println()
		fmt.Println(runtime.Generate(prompt, generationSteps, model.GenerateOptions{Greedy: opts.greedy}))
	}
}
