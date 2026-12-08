// Package paralleltest checks the multi-core additions in lattigo_patch/zz_parallel.go against the library's own
// serial code. Small parameters (N = 2^13) keep it fast and light: `go test ./paralleltest`.
package paralleltest

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ldsec/lattigo/v2/ckks_fv"
)

func smallParams() *ckks_fv.Parameters {
	params := ckks_fv.DefaultParams[ckks_fv.PN13QP218].Copy()
	params.SetPlainModulus(ckks_fv.RubatoParams[ckks_fv.RUBATO128S].PlainModulus)
	params.SetLogFVSlots(params.LogN())
	return params
}

func equalCiphertexts(a, b *ckks_fv.Ciphertext) error {
	if a.Level() != b.Level() || a.Degree() != b.Degree() || a.IsNTT() != b.IsNTT() {
		return fmt.Errorf("shape differs: level %d/%d degree %d/%d ntt %v/%v",
			a.Level(), b.Level(), a.Degree(), b.Degree(), a.IsNTT(), b.IsNTT())
	}
	for k := range a.Value() {
		for j := range a.Value()[k].Coeffs {
			ra, rb := a.Value()[k].Coeffs[j], b.Value()[k].Coeffs[j]
			for i := range ra {
				if ra[i] != rb[i] {
					return fmt.Errorf("coefficient differs at poly %d limb %d index %d", k, j, i)
				}
			}
		}
	}
	return nil
}

// The parallel keystream must be bit-identical to MFVRubato.Crypt, for any number of workers.
func TestRubatoCryptParallelMatchesSerial(t *testing.T) {
	params := smallParams()
	rp := ckks_fv.RubatoParams[ckks_fv.RUBATO128S]

	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(64)
	rlk := kgen.GenRelinearizationKey(sk)
	encoder := ckks_fv.NewMFVEncoder(params)
	encryptor := ckks_fv.NewMFVEncryptorFromPk(params, pk)
	evaluator := ckks_fv.NewMFVEvaluator(params, ckks_fv.EvaluationKey{Rlk: rlk}, nil)
	rubato := ckks_fv.NewMFVRubato(ckks_fv.RUBATO128S, params, encoder, encryptor, evaluator, 0)
	initial := ckks_fv.RubatoInitialStates(rubato)

	// Rubato key ciphertexts, built the way the client builds them.
	slots := params.FVSlots()
	kCt := make([]*ckks_fv.Ciphertext, rp.Blocksize)
	for i := range kCt {
		dup := make([]uint64, slots)
		for j := range dup {
			dup[j] = uint64(1000*i + 7)
		}
		pt := ckks_fv.NewPlaintextFV(params)
		encoder.EncodeUintSmall(dup, pt)
		kCt[i] = encryptor.EncryptNew(pt)
	}
	nonces := make([][]byte, slots)
	for i := range nonces {
		nonces[i] = []byte{byte(i), byte(i >> 8), byte(i >> 16), 0, 0, 0, 0, 0}
	}
	counter := []byte("0123456789abcdef")
	modDown := make([]int, rp.NumRound+1) // no modulus switching: noise is irrelevant for bit-equality

	serial := rubato.Crypt(nonces, counter, kCt, modDown)
	want := make([]*ckks_fv.Ciphertext, rp.Blocksize-4)
	for i := range want {
		want[i] = serial[i].CopyNew().Ciphertext()
	}

	for _, nw := range []int{1, 3, 4} {
		workers := make([]ckks_fv.RubatoWorker, nw)
		for i := range workers {
			workers[i] = ckks_fv.RubatoWorker{Evaluator: ckks_fv.IsolatedMFVEvaluator(evaluator), Encoder: ckks_fv.NewMFVEncoder(params)}
		}
		got := ckks_fv.RubatoCryptParallel(rubato, initial, workers, nonces, counter, kCt, modDown)
		for i := range want {
			if err := equalCiphertexts(want[i], got[i]); err != nil {
				t.Fatalf("%d workers, output word %d: %v", nw, i, err)
			}
		}
		// the same call again must work without any Reset and give the same result
		got = ckks_fv.RubatoCryptParallel(rubato, initial, workers, nonces, counter, kCt, modDown)
		for i := range want {
			if err := equalCiphertexts(want[i], got[i]); err != nil {
				t.Fatalf("%d workers, second call, output word %d: %v", nw, i, err)
			}
		}
	}
}

func TestParallelForCoversAllIndicesAndPropagatesPanics(t *testing.T) {
	const n = 1000
	seen := make([]int32, n)
	ckks_fv.ParallelFor(7, n, func(_, i int) { seen[i]++ })
	for i, c := range seen {
		if c != 1 {
			t.Fatalf("index %d ran %d times", i, c)
		}
	}

	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("a panic inside a task must reach the caller")
			}
		}()
		ckks_fv.ParallelFor(4, 100, func(_, i int) {
			if i == 50 {
				panic("boom")
			}
		})
	}()
}

// ----------------------------------------------------------------------------------------------------------
// Regression tests for the bug that broke multi-worker runs: the library's MFVEvaluator.ShallowCopy does not
// copy the rotation lookup table, so SlotsToCoeffs (which rotates) panicked on every copy.
// ----------------------------------------------------------------------------------------------------------

type fvSetup struct {
	params    *ckks_fv.Parameters
	encoder   ckks_fv.MFVEncoder
	encryptor ckks_fv.MFVEncryptor
	ev        ckks_fv.MFVEvaluator
}

func newFVSetup() *fvSetup {
	params := smallParams()
	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(64)
	rlk := kgen.GenRelinearizationKey(sk)
	encoder := ckks_fv.NewMFVEncoder(params)
	pDcds := encoder.GenSlotToCoeffMatFV(2)
	rtks := kgen.GenRotationKeysForRotations(kgen.GenRotationIndexesForSlotsToCoeffsMat(pDcds), true, sk)
	return &fvSetup{
		params:    params,
		encoder:   encoder,
		encryptor: ckks_fv.NewMFVEncryptorFromPk(params, pk),
		ev:        ckks_fv.NewMFVEvaluator(params, ckks_fv.EvaluationKey{Rlk: rlk, Rtks: rtks}, pDcds),
	}
}

func (f *fvSetup) encrypt(seed uint64) *ckks_fv.Ciphertext {
	vals := make([]uint64, f.params.FVSlots())
	for i := range vals {
		vals[i] = (uint64(i)*7 + seed) % f.params.PlainModulus()
	}
	pt := ckks_fv.NewPlaintextFV(f.params)
	f.encoder.EncodeUintSmall(vals, pt)
	return f.encryptor.EncryptNew(pt)
}

// Isolated copies must give exactly the original's SlotsToCoeffs result, also when several run at once.
func TestIsolatedMFVEvaluatorSlotsToCoeffsMatchesOriginal(t *testing.T) {
	f := newFVSetup()
	inputs := make([]*ckks_fv.Ciphertext, 4)
	want := make([]*ckks_fv.Ciphertext, 4)
	for i := range inputs {
		inputs[i] = f.encrypt(uint64(3 + i))
		want[i] = f.ev.SlotsToCoeffs(inputs[i], nil)
	}

	copies := make([]ckks_fv.MFVEvaluator, 4)
	for i := range copies {
		copies[i] = ckks_fv.IsolatedMFVEvaluator(f.ev)
	}
	got := make([]*ckks_fv.Ciphertext, 4)
	ckks_fv.ParallelFor(4, 4, func(w, i int) { got[i] = copies[w].SlotsToCoeffs(inputs[i], nil) })
	for i := range want {
		if err := equalCiphertexts(want[i], got[i]); err != nil {
			t.Fatalf("input %d: %v", i, err)
		}
	}
	// plain rotations as well
	rot := f.ev.RotateRowsNew(inputs[0])
	if err := equalCiphertexts(rot, copies[0].RotateRowsNew(inputs[0])); err != nil {
		t.Fatalf("RotateRows on a copy: %v", err)
	}
}

// The CKKS side: concurrent isolated copies must reproduce the original's rotations and constant products.
func TestIsolatedCKKSEvaluatorConcurrentOpsMatchOriginal(t *testing.T) {
	params := smallParams()
	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(64)
	rlk := kgen.GenRelinearizationKey(sk)
	rtks := kgen.GenRotationKeysForRotations([]int{1, -1, 34, -34}, true, sk)
	ev := ckks_fv.NewCKKSEvaluator(params, ckks_fv.EvaluationKey{Rlk: rlk, Rtks: rtks})
	encoder := ckks_fv.NewCKKSEncoder(params)
	encryptor := ckks_fv.NewCKKSEncryptorFromPk(params, pk)

	vals := make([]complex128, params.Slots())
	for i := range vals {
		vals[i] = complex(float64(i%97)/97-0.5, 0)
	}
	ct := encryptor.EncryptNew(encoder.EncodeComplexNew(vals, params.LogSlots()))

	op := func(e ckks_fv.CKKSEvaluator) *ckks_fv.Ciphertext {
		out := e.MultByConstNew(ct, 5.0)
		for _, k := range []int{1, -1, 34, -34} {
			e.Sub(out, e.RotateNew(ct, k), out)
		}
		return out
	}
	want := op(ev)

	const n = 6
	copies := make([]ckks_fv.CKKSEvaluator, n)
	for i := range copies {
		copies[i] = ckks_fv.IsolatedCKKSEvaluator(ev)
	}
	got := make([]*ckks_fv.Ciphertext, n)
	ckks_fv.ParallelFor(n, n, func(w, i int) { got[i] = op(copies[w]) })
	for i := range got {
		if err := equalCiphertexts(want, got[i]); err != nil {
			t.Fatalf("copy %d: %v", i, err)
		}
	}
}

// ----------------------------------------------------------------------------------------------------------
// HalfBootstrapper copies, tested on a scaled-down instance (N = 2^12, same moduli and structure as the real
// parameter set): a copy must produce exactly what the original produces, also when several copies run at once.
// ----------------------------------------------------------------------------------------------------------

type hbSetup struct {
	hb  *ckks_fv.HalfBootstrapper
	mk  func(seed int) *ckks_fv.Ciphertext
	hp  *ckks_fv.HalfBootParameters
	par *ckks_fv.Parameters
}

func newHBSetup(t *testing.T) *hbSetup {
	hp := ckks_fv.RtFRubatoParams[0].Copy()
	hp.LogN, hp.LogSlots, hp.H = 12, 11, 64
	params, err := hp.Params()
	if err != nil {
		t.Fatal(err)
	}
	// like common.NewParams: the plaintext modulus is set after Params()
	params.SetPlainModulus(ckks_fv.RubatoParams[ckks_fv.RUBATO128S].PlainModulus)
	params.SetLogFVSlots(params.LogN())
	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(hp.H)
	rlk := kgen.GenRelinearizationKey(sk)
	rtks := kgen.GenRotationKeysForRotations(kgen.GenRotationIndexesForHalfBoot(params.LogSlots(), hp), true, sk)
	hb, err := ckks_fv.NewHalfBootstrapper(params, hp, ckks_fv.BootstrappingKey{Rlk: rlk, Rtks: rtks})
	if err != nil {
		t.Fatal(err)
	}
	encoder := ckks_fv.NewCKKSEncoder(params)
	encryptor := ckks_fv.NewCKKSEncryptorFromPk(params, pk)
	mk := func(seed int) *ckks_fv.Ciphertext {
		vals := make([]complex128, params.Slots())
		for i := range vals {
			vals[i] = complex(float64((i*31+seed*17)%101)/101-0.5, 0)
		}
		return encryptor.EncryptNew(encoder.EncodeComplexAtLvlNew(0, vals, params.LogSlots()))
	}
	return &hbSetup{hb: hb, mk: mk, hp: hp, par: params}
}

func halfBootCopy(ct *ckks_fv.Ciphertext) *ckks_fv.Ciphertext { return ct.CopyNew().Ciphertext() }

func TestHalfBootstrapperCopyMatchesOriginal(t *testing.T) {
	s := newHBSetup(t)
	cp := s.hb.ShallowCopy() // made before the original has run, like a fresh bootstrapper
	in := s.mk(1)

	a0, a1 := s.hb.HalfBoot(halfBootCopy(in), false)
	b0, b1 := cp.HalfBoot(halfBootCopy(in), false)
	if err := equalCiphertexts(a0, b0); err != nil {
		t.Fatalf("ct0: %v", err)
	}
	if err := equalCiphertexts(a1, b1); err != nil {
		t.Fatalf("ct1: %v", err)
	}
}

func TestHalfBootstrapperCopiesRunConcurrently(t *testing.T) {
	s := newHBSetup(t)
	const n = 4
	seq := make([]*ckks_fv.HalfBootstrapper, n)
	par := make([]*ckks_fv.HalfBootstrapper, n)
	inputs := make([]*ckks_fv.Ciphertext, n)
	for i := 0; i < n; i++ {
		seq[i], par[i], inputs[i] = s.hb.ShallowCopy(), s.hb.ShallowCopy(), s.mk(i+1)
	}
	want0, want1 := make([]*ckks_fv.Ciphertext, n), make([]*ckks_fv.Ciphertext, n)
	for i := 0; i < n; i++ {
		want0[i], want1[i] = seq[i].HalfBoot(halfBootCopy(inputs[i]), false)
	}
	got0, got1 := make([]*ckks_fv.Ciphertext, n), make([]*ckks_fv.Ciphertext, n)
	// exactly one input per copy, all started together
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got0[i], got1[i] = par[i].HalfBoot(halfBootCopy(inputs[i]), false)
		}(i)
	}
	wg.Wait()
	for i := 0; i < n; i++ {
		// worker w processed input i, but every copy is identical, so compare by input
		if err := equalCiphertexts(want0[i], got0[i]); err != nil {
			t.Fatalf("input %d ct0: %v", i, err)
		}
		if err := equalCiphertexts(want1[i], got1[i]); err != nil {
			t.Fatalf("input %d ct1: %v", i, err)
		}
	}
}

// ----------------------------------------------------------------------------------------------------------
// The same checks WITH modulus switching. A zero schedule never reaches the rescale / modulus-switch code, which
// is exactly where evaluator copies used to corrupt each other through a shared ring scratch polynomial.
// ----------------------------------------------------------------------------------------------------------

// modDownSchedule spreads single modulus switches over the rounds, like the tuned tables do, within the levels
// the small parameter set has.
func modDownSchedule(params *ckks_fv.Parameters, numRound int) []int {
	s := make([]int, numRound+1)
	left := params.MaxLevel() - 1
	for _, i := range []int{0, 2, 3, 5} {
		if left > 0 && i < len(s) {
			s[i] = 1
			left--
		}
	}
	return s
}

func TestRubatoCryptParallelMatchesSerialWithModulusSwitching(t *testing.T) {
	params := smallParams()
	rp := ckks_fv.RubatoParams[ckks_fv.RUBATO128S]
	modDown := modDownSchedule(params, rp.NumRound)
	t.Logf("modulus switch schedule %v (max level %d)", modDown, params.MaxLevel())

	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(64)
	rlk := kgen.GenRelinearizationKey(sk)
	encoder := ckks_fv.NewMFVEncoder(params)
	encryptor := ckks_fv.NewMFVEncryptorFromPk(params, pk)
	evaluator := ckks_fv.NewMFVEvaluator(params, ckks_fv.EvaluationKey{Rlk: rlk}, nil)
	rubato := ckks_fv.NewMFVRubato(ckks_fv.RUBATO128S, params, encoder, encryptor, evaluator, modDown[0])
	initial := ckks_fv.RubatoInitialStates(rubato)

	slots := params.FVSlots()
	kCt := make([]*ckks_fv.Ciphertext, rp.Blocksize)
	for i := range kCt {
		dup := make([]uint64, slots)
		for j := range dup {
			dup[j] = uint64(1000*i + 7)
		}
		pt := ckks_fv.NewPlaintextFV(params)
		encoder.EncodeUintSmall(dup, pt)
		kCt[i] = encryptor.EncryptNew(pt)
		if modDown[0] > 0 { // the server applies the initial switch to the uploaded key ciphertexts
			evaluator.ModSwitchMany(kCt[i], kCt[i], modDown[0])
		}
	}
	nonces := make([][]byte, slots)
	for i := range nonces {
		nonces[i] = []byte{byte(i), byte(i >> 8), byte(i >> 16), 0, 0, 0, 0, 0}
	}
	counter := []byte("0123456789abcdef")

	serial := rubato.Crypt(nonces, counter, kCt, modDown)
	want := make([]*ckks_fv.Ciphertext, rp.Blocksize-4)
	for i := range want {
		want[i] = serial[i].CopyNew().Ciphertext()
	}

	for _, nw := range []int{1, 4} {
		workers := make([]ckks_fv.RubatoWorker, nw)
		for i := range workers {
			workers[i] = ckks_fv.RubatoWorker{Evaluator: ckks_fv.IsolatedMFVEvaluator(evaluator), Encoder: ckks_fv.NewMFVEncoder(params)}
		}
		got := ckks_fv.RubatoCryptParallel(rubato, initial, workers, nonces, counter, kCt, modDown)
		for i := range want {
			if err := equalCiphertexts(want[i], got[i]); err != nil {
				t.Fatalf("%d workers, output word %d: %v", nw, i, err)
			}
		}
	}
}

func TestIsolatedMFVEvaluatorSlotsToCoeffsWithModulusSwitching(t *testing.T) {
	f := newFVSetup()
	stc := make([]int, 32) // like the tuned StCModDown table: a few single switches
	stc[0], stc[2] = 1, 1

	const n = 4
	inputs := make([]*ckks_fv.Ciphertext, n)
	want := make([]*ckks_fv.Ciphertext, n)
	for i := range inputs {
		inputs[i] = f.encrypt(uint64(5 + i))
		want[i] = f.ev.SlotsToCoeffs(inputs[i].CopyNew().Ciphertext(), stc)
	}
	copies := make([]ckks_fv.MFVEvaluator, n)
	for i := range copies {
		copies[i] = ckks_fv.IsolatedMFVEvaluator(f.ev)
	}
	got := make([]*ckks_fv.Ciphertext, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ { // one input per copy, all started together
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got[i] = copies[i].SlotsToCoeffs(inputs[i].CopyNew().Ciphertext(), stc)
			if lvl := got[i].Level(); lvl > 0 {
				copies[i].ModSwitchMany(got[i], got[i], lvl)
			}
		}(i)
	}
	wg.Wait()
	for i := range want {
		if lvl := want[i].Level(); lvl > 0 {
			f.ev.ModSwitchMany(want[i], want[i], lvl)
		}
		if err := equalCiphertexts(want[i], got[i]); err != nil {
			t.Fatalf("input %d: %v", i, err)
		}
	}
}

// ----------------------------------------------------------------------------------------------------------
// The test that reproduces the garbage-image bug directly. ring.Ring keeps a scratch polynomial that every
// multi-level modulus switch overwrites; evaluator copies that share a Ring corrupt each other's results
// (silently: no panic, and not reliably caught by the race detector). Each concurrent result is compared with a
// sequential reference. Without ring.Ring.ShallowCopy in the isolated evaluators, roughly one result in eight is
// wrong; with it, none.
// ----------------------------------------------------------------------------------------------------------

func TestConcurrentMultiLevelModulusSwitchIsNotCorrupted(t *testing.T) {
	prev := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(prev)

	f := newFVSetup()
	const workers, rounds, nbSwitch = 4, 300, 3

	inputs := make([]*ckks_fv.Ciphertext, workers)
	want := make([]*ckks_fv.Ciphertext, workers)
	for i := range inputs {
		inputs[i] = f.encrypt(uint64(3 + i))
		want[i] = inputs[i].CopyNew().Ciphertext()
		f.ev.ModSwitchMany(want[i], want[i], nbSwitch) // sequential reference
	}
	copies := make([]ckks_fv.MFVEvaluator, workers)
	for i := range copies {
		copies[i] = ckks_fv.IsolatedMFVEvaluator(f.ev)
	}

	var bad int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for it := 0; it < rounds; it++ {
				c := inputs[w].CopyNew().Ciphertext()
				copies[w].ModSwitchMany(c, c, nbSwitch)
				if equalCiphertexts(want[w], c) != nil {
					atomic.AddInt64(&bad, 1)
				}
			}
		}(w)
	}
	wg.Wait()
	if bad != 0 {
		t.Fatalf("%d of %d concurrent multi-level modulus switches were corrupted", bad, workers*rounds)
	}
}