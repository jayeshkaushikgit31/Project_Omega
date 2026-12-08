package main

import (
	"errors"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Results must be emitted in order exactly once each, even when tasks finish out of order.
func TestRunOrderedEmitsInOrder(t *testing.T) {
	const n = 12
	var got []int
	err := runOrdered(4, n,
		func(_, i int) ([][]byte, error) {
			time.Sleep(time.Duration(rand.Intn(20)) * time.Millisecond) // finish out of order
			return [][]byte{{byte(i)}}, nil
		},
		func(i int, parts [][]byte) error {
			if parts[0][0] != byte(i) {
				t.Errorf("word %d carries the data of word %d", i, parts[0][0])
			}
			got = append(got, i)
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != n {
		t.Fatalf("emitted %d of %d words", len(got), n)
	}
	for i, v := range got {
		if v != i {
			t.Fatalf("emission order %v", got)
		}
	}
}

// Every worker index must stay within [0, workers) and no worker may run two tasks at once.
func TestRunOrderedWorkerIndicesAreExclusive(t *testing.T) {
	const workers = 3
	var busy [workers]int32
	err := runOrdered(workers, 30,
		func(k, _ int) ([][]byte, error) {
			if atomic.AddInt32(&busy[k], 1) != 1 {
				t.Errorf("worker %d runs two tasks at once", k)
			}
			time.Sleep(2 * time.Millisecond)
			atomic.AddInt32(&busy[k], -1)
			return nil, nil
		},
		func(int, [][]byte) error { return nil })
	if err != nil {
		t.Fatal(err)
	}
}

// A failing task: words before it are emitted, the error is returned, and nothing keeps running afterwards.
func TestRunOrderedTaskErrorAborts(t *testing.T) {
	boom := errors.New("boom")
	var emitted []int
	var running int32
	err := runOrdered(2, 12,
		func(_, i int) ([][]byte, error) {
			atomic.AddInt32(&running, 1)
			defer atomic.AddInt32(&running, -1)
			time.Sleep(3 * time.Millisecond)
			if i == 5 {
				return nil, boom
			}
			return [][]byte{{byte(i)}}, nil
		},
		func(i int, _ [][]byte) error { emitted = append(emitted, i); return nil })
	if !errors.Is(err, boom) {
		t.Fatalf("got %v, want %v", err, boom)
	}
	if len(emitted) != 5 {
		t.Fatalf("emitted %v, want exactly words 0..4", emitted)
	}
	if atomic.LoadInt32(&running) != 0 {
		t.Fatal("tasks still running after runOrdered returned")
	}
}

// A panic in a task becomes an error instead of killing the process.
func TestRunOrderedRecoversPanics(t *testing.T) {
	err := runOrdered(3, 6,
		func(_, i int) ([][]byte, error) {
			if i == 2 {
				panic("kaboom")
			}
			return nil, nil
		},
		func(int, [][]byte) error { return nil })
	if err == nil {
		t.Fatal("the panic was swallowed")
	}
}

// A failing emit (client went away) stops the remaining work.
func TestRunOrderedEmitErrorAborts(t *testing.T) {
	var mu sync.Mutex
	started := 0
	gone := errors.New("client gone")
	err := runOrdered(1, 12,
		func(_, i int) ([][]byte, error) {
			mu.Lock()
			started++
			mu.Unlock()
			time.Sleep(2 * time.Millisecond)
			return nil, nil
		},
		func(i int, _ [][]byte) error {
			if i == 1 {
				return gone
			}
			return nil
		})
	if !errors.Is(err, gone) {
		t.Fatalf("got %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if started == 12 {
		t.Fatal("all tasks ran although the emitter had failed")
	}
}

func TestFirstMismatch(t *testing.T) {
	a := [][]byte{{1, 2}, {3}}
	same := [][]byte{{1, 2}, {3}}
	diff := [][]byte{{1, 2}, {4}}
	if err := firstMismatch([][][]byte{a, same, same}, make([]error, 3)); err != nil {
		t.Fatalf("identical outputs reported as mismatch: %v", err)
	}
	if err := firstMismatch([][][]byte{a, same, diff}, make([]error, 3)); err == nil {
		t.Fatal("a differing worker went unnoticed")
	}
	if err := firstMismatch([][][]byte{a, a[:1]}, make([]error, 2)); err == nil {
		t.Fatal("a missing part went unnoticed")
	}
	if err := firstMismatch([][][]byte{a, same}, []error{nil, errors.New("x")}); err == nil {
		t.Fatal("a failed worker went unnoticed")
	}
}