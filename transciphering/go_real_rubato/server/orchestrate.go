package main

import (
	"bytes"
	"fmt"
	"sync/atomic"

	"github.com/ldsec/lattigo/v2/ckks_fv"
)

var errAborted = fmt.Errorf("aborted")

type taskResult struct {
	parts [][]byte
	err   error
	done  chan struct{}
}

// runOrdered runs task(worker, i) for i in [0, n) on `workers` goroutines, but hands the results to emit in
// ascending i order as soon as each one (and all before it) is ready, so a streaming HTTP response can start
// while later words are still computing.
//
//   - A failing task or a failing emit stops new tasks from starting (they return errAborted) and the first
//     error is returned; runOrdered only returns after every goroutine has stopped, so the caller may reuse the
//     shared state immediately.
//   - A panic inside task is converted into an error.
func runOrdered(workers, n int, task func(worker, i int) ([][]byte, error), emit func(i int, parts [][]byte) error) error {
	res := make([]*taskResult, n)
	for i := range res {
		res[i] = &taskResult{done: make(chan struct{})}
	}
	var abort int32
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		ckks_fv.ParallelFor(workers, n, func(k, i int) {
			defer close(res[i].done)
			defer func() {
				if r := recover(); r != nil {
					res[i].err = fmt.Errorf("computation failed: %v", r)
				}
			}()
			if atomic.LoadInt32(&abort) != 0 {
				res[i].err = errAborted
				return
			}
			res[i].parts, res[i].err = task(k, i)
		})
	}()

	var firstErr error
	for i := 0; i < n; i++ {
		<-res[i].done
		if firstErr == nil {
			if res[i].err != nil {
				firstErr = res[i].err
				atomic.StoreInt32(&abort, 1)
			} else if err := emit(i, res[i].parts); err != nil {
				firstErr = err
				atomic.StoreInt32(&abort, 1)
			}
		}
		res[i].parts = nil
	}
	<-finished
	return firstErr
}

// firstMismatch checks that every worker produced exactly what worker 0 produced (or reports the first failure).
func firstMismatch(outs [][][]byte, errs []error) error {
	for k := range outs {
		if errs[k] != nil {
			return fmt.Errorf("worker %d failed: %w", k, errs[k])
		}
	}
	for k := 1; k < len(outs); k++ {
		if len(outs[k]) != len(outs[0]) {
			return fmt.Errorf("worker %d returned %d parts, worker 0 returned %d", k, len(outs[k]), len(outs[0]))
		}
		for h := range outs[0] {
			if !bytes.Equal(outs[0][h], outs[k][h]) {
				return fmt.Errorf("worker %d produced a different result than worker 0 (part %d)", k, h)
			}
		}
	}
	return nil
}