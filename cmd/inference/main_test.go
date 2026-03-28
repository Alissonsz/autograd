package main

import "testing"

func TestInferenceFlagsDefaultCheckpoint(t *testing.T) {
	opts, err := parseInferenceOptions(nil)
	if err != nil {
		t.Fatalf("parseInferenceOptions() error = %v", err)
	}

	if opts.checkpointPath != checkpointPath {
		t.Fatalf("checkpointPath = %q, want %q", opts.checkpointPath, checkpointPath)
	}

	if opts.greedy {
		t.Fatal("greedy = true, want false")
	}
}

func TestInferenceFlagsOverrideCheckpoint(t *testing.T) {
	opts, err := parseInferenceOptions([]string{"-greedy", "-checkpoint", "weights_iter_250000.json"})
	if err != nil {
		t.Fatalf("parseInferenceOptions() error = %v", err)
	}

	if !opts.greedy {
		t.Fatal("greedy = false, want true")
	}

	if opts.checkpointPath != "weights_iter_250000.json" {
		t.Fatalf("checkpointPath = %q, want %q", opts.checkpointPath, "weights_iter_250000.json")
	}
}
