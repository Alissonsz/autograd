package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestStartProfilingWritesProfileFiles(t *testing.T) {
	tempDir := t.TempDir()
	cpuPath := filepath.Join(tempDir, "cpu.prof")
	memPath := filepath.Join(tempDir, "mem.prof")

	session, err := startProfiling(profileConfig{
		cpuPath: cpuPath,
		memPath: memPath,
	})
	if err != nil {
		t.Fatalf("startProfiling() error = %v", err)
	}

	buf := make([][]byte, 0, 16)
	for range 16 {
		buf = append(buf, make([]byte, 1024))
	}
	_ = buf

	if err := session.stop(); err != nil {
		t.Fatalf("session.stop() error = %v", err)
	}

	assertNonEmptyFile(t, cpuPath)
	assertNonEmptyFile(t, memPath)
}

func TestStartProfilingWithoutPathsIsNoOp(t *testing.T) {
	session, err := startProfiling(profileConfig{})
	if err != nil {
		t.Fatalf("startProfiling() error = %v", err)
	}

	if err := session.stop(); err != nil {
		t.Fatalf("session.stop() error = %v", err)
	}
}

func TestParseTrainOptionsDefaultsAndOverrides(t *testing.T) {
	defaults, err := parseTrainOptions(nil)
	if err != nil {
		t.Fatalf("parseTrainOptions(defaults) error = %v", err)
	}

	if defaults.iterations != trainingIterations {
		t.Fatalf("default iterations = %d, want %d", defaults.iterations, trainingIterations)
	}

	overrides, err := parseTrainOptions([]string{
		"--profile-cpu", "cpu.prof",
		"--profile-mem", "mem.prof",
		"--profile-iters", "123",
	})
	if err != nil {
		t.Fatalf("parseTrainOptions(overrides) error = %v", err)
	}

	if overrides.iterations != 123 {
		t.Fatalf("override iterations = %d, want 123", overrides.iterations)
	}

	if overrides.profile.cpuPath != "cpu.prof" {
		t.Fatalf("cpu path = %q, want %q", overrides.profile.cpuPath, "cpu.prof")
	}

	if overrides.profile.memPath != "mem.prof" {
		t.Fatalf("mem path = %q, want %q", overrides.profile.memPath, "mem.prof")
	}
}

func assertNonEmptyFile(t *testing.T, path string) {
	t.Helper()

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("os.Stat(%q) error = %v", path, err)
	}

	if info.Size() == 0 {
		t.Fatalf("file %q is empty", path)
	}
}
