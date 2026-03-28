package main

import (
	"flag"
	"os"
	"runtime"
	"runtime/pprof"
)

type profileConfig struct {
	cpuPath string
	memPath string
}

type profileSession struct {
	cpuFile *os.File
	memFile *os.File
	cpuOn   bool
}

type trainOptions struct {
	iterations int
	profile    profileConfig
}

func parseTrainOptions(args []string) (trainOptions, error) {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	iterations := fs.Int("profile-iters", trainingIterations, "iterations to run for profiling or short training")
	cpuPath := fs.String("profile-cpu", "", "write CPU profile to path")
	memPath := fs.String("profile-mem", "", "write heap profile to path")

	if err := fs.Parse(args); err != nil {
		return trainOptions{}, err
	}

	return trainOptions{
		iterations: *iterations,
		profile: profileConfig{
			cpuPath: *cpuPath,
			memPath: *memPath,
		},
	}, nil
}

func startProfiling(cfg profileConfig) (*profileSession, error) {
	session := &profileSession{}

	if cfg.cpuPath != "" {
		file, err := os.Create(cfg.cpuPath)
		if err != nil {
			return nil, err
		}
		if err := pprof.StartCPUProfile(file); err != nil {
			_ = file.Close()
			return nil, err
		}
		session.cpuFile = file
		session.cpuOn = true
	}

	if cfg.memPath != "" {
		file, err := os.Create(cfg.memPath)
		if err != nil {
			if session.cpuOn {
				pprof.StopCPUProfile()
			}
			if session.cpuFile != nil {
				_ = session.cpuFile.Close()
			}
			return nil, err
		}
		session.memFile = file
	}

	return session, nil
}

func (s *profileSession) stop() error {
	if s == nil {
		return nil
	}

	var stopErr error
	if s.cpuOn {
		pprof.StopCPUProfile()
		s.cpuOn = false
	}

	if s.memFile != nil {
		runtime.GC()
		if err := pprof.WriteHeapProfile(s.memFile); err != nil {
			stopErr = err
		}
	}

	if s.cpuFile != nil {
		if err := s.cpuFile.Close(); err != nil && stopErr == nil {
			stopErr = err
		}
	}

	if s.memFile != nil {
		if err := s.memFile.Close(); err != nil && stopErr == nil {
			stopErr = err
		}
	}

	return stopErr
}
