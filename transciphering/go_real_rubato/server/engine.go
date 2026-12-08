//go:build !fakeengine

package main

import (
	"fmt"
	"math"
	"math/bits"
	"sort"
	"sync"
	"time"

	"go_real_rubato/common"

	"github.com/ldsec/lattigo/v2/ckks_fv"
)

// staticState is everything that does not depend on a client: parameters and the (expensive) SlotsToCoeffs
// matrices. It is computed once at start-up and shared by all sessions.
type staticState struct {
	cfg        common.Config
	params     *ckks_fv.Parameters
	hbtpParams *ckks_fv.HalfBootParameters
	fvEncoder  ckks_fv.MFVEncoder
	pDcds      [][]*ckks_fv.PtDiagMatrixT

	baseRotations []int // HalfBoot + SlotsToCoeffs rotations
	rubatoModDown []int // tuned FV keystream modulus-switching schedule
	stcModDown    []int // tuned SlotsToCoeffs modulus-switching schedule (radix 2)
	hbInputScale  float64
}

func newStaticState() *staticState {
	st := &staticState{cfg: common.GetConfig()}
	st.params, st.hbtpParams = common.NewParams()

	logf("precomputing SlotsToCoeffs matrices (one-time, takes a while)...")
	t0 := time.Now()
	kgen := ckks_fv.NewKeyGenerator(st.params) // only used to enumerate rotation indexes; holds no secret
	st.fvEncoder = ckks_fv.NewMFVEncoder(st.params)
	// GenSlotToCoeffMatFV only special-cases radix 0 and 2; any other value silently becomes radix 1 (deepest).
	st.pDcds = st.fvEncoder.GenSlotToCoeffMatFV(2)

	hb := kgen.GenRotationIndexesForHalfBoot(st.params.LogSlots(), st.hbtpParams)
	stc := kgen.GenRotationIndexesForSlotsToCoeffsMat(st.pDcds)
	st.baseRotations = append(append([]int{}, hb...), stc...)

	st.rubatoModDown = ckks_fv.RubatoModDownParams[common.RubatoParamIndex].CipherModDown
	st.stcModDown = ckks_fv.RubatoModDownParams[common.RubatoParamIndex].StCModDown
	st.hbInputScale = math.Exp2(math.Round(math.Log2(
		float64(st.params.Qi()[0]) / float64(st.params.PlainModulus()) * st.cfg.MessageScaling)))
	logf("precomputation done in %.1fs (%d base rotation indexes)", time.Since(t0).Seconds(), len(st.baseRotations))
	return st
}

// requiredGaloisElements lists every Galois element the evaluation needs for this tile geometry: HalfBoot,
// SlotsToCoeffs, the four stencil rotations of the 3x3 filter, and the row rotation (conjugation).
func (st *staticState) requiredGaloisElements(rowWidth int) []uint64 {
	rot := append(append([]int{}, st.baseRotations...), 1, -1, rowWidth, -rowWidth)
	set := map[uint64]struct{}{}
	for _, k := range rot {
		set[st.params.GaloisElementForColumnRotationBy(k)] = struct{}{}
	}
	set[st.params.GaloisElementForRowRotation()] = struct{}{}
	out := make([]uint64, 0, len(set))
	for g := range set {
		out = append(out, g)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// worker owns the private scratch state one goroutine needs. Keys, SlotsToCoeffs matrices and DFT matrices are
// SHARED between workers (read-only); only evaluator buffers and encoder scratch polynomials are per worker.
type worker struct {
	fv  ckks_fv.MFVEvaluator
	enc ckks_fv.MFVEncoder
	hb  *ckks_fv.HalfBootstrapper
	ck  ckks_fv.CKKSEvaluator
}

// sessionEngine is the evaluator state built from ONE client's public material.
type sessionEngine struct {
	st            *staticState
	rowWidth      int
	fvEvaluator   ckks_fv.MFVEvaluator
	ckksEvaluator ckks_fv.CKKSEvaluator
	hbtp          *ckks_fv.HalfBootstrapper
	rubato        ckks_fv.MFVRubato
	kCt           []*ckks_fv.Ciphertext
	nonces        [][]byte

	initial       []*ckks_fv.Ciphertext // encrypted public initial states, reused by every batch
	pool          []*worker
	rubatoWorkers []ckks_fv.RubatoWorker
}

// buildSession wires the evaluators from the client's public key, relinearisation key, rotation keys and the
// FV-encrypted Rubato key. The server never learns the secret key or the Rubato key.
func (st *staticState) buildSession(pk *ckks_fv.PublicKey, rlk *ckks_fv.RelinearizationKey,
	rtks *ckks_fv.RotationKeySet, kCt []*ckks_fv.Ciphertext, rowWidth int) (e *sessionEngine, err error) {

	defer func() {
		if r := recover(); r != nil {
			e, err = nil, fmt.Errorf("session setup failed: %v", r)
		}
	}()
	if len(kCt) != st.cfg.Blocksize {
		return nil, fmt.Errorf("got %d key ciphertexts, expected %d", len(kCt), st.cfg.Blocksize)
	}

	e = &sessionEngine{st: st, rowWidth: rowWidth, kCt: kCt}
	evalKey := ckks_fv.EvaluationKey{Rlk: rlk, Rtks: rtks}
	e.fvEvaluator = ckks_fv.NewMFVEvaluator(st.params, evalKey, st.pDcds)
	e.ckksEvaluator = ckks_fv.NewCKKSEvaluator(st.params, evalKey)

	logf("building the half-bootstrapper (takes a while)...")
	e.hbtp, err = ckks_fv.NewHalfBootstrapper(st.params, st.hbtpParams, ckks_fv.BootstrappingKey{Rlk: rlk, Rtks: rtks})
	if err != nil {
		return nil, err
	}

	// NewMFVRubato encrypts the public initial states 1..16 under the client's public key.
	encryptor := ckks_fv.NewMFVEncryptorFromPk(st.params, pk)
	e.rubato = ckks_fv.NewMFVRubato(common.RubatoParamIndex, st.params, st.fvEncoder, encryptor,
		e.fvEvaluator, st.rubatoModDown[0])
	// They encrypt public constants, so every batch can start from copies instead of re-encrypting (Reset).
	e.initial = ckks_fv.RubatoInitialStates(e.rubato)

	// The client uploads the key ciphertexts at full level; apply the tuned initial modulus switch here.
	for _, c := range e.kCt {
		e.fvEvaluator.ModSwitchMany(c, c, st.rubatoModDown[0])
	}

	e.nonces = make([][]byte, st.params.FVSlots())
	for i := range e.nonces {
		e.nonces[i] = common.Nonce(i)
	}

	// Worker pool. Worker 0 reuses the evaluators built above; the others are cheap copies that share all keys.
	n := numWorkers
	if n < 1 {
		n = 1
	}
	e.pool = make([]*worker, n)
	e.rubatoWorkers = make([]ckks_fv.RubatoWorker, n)
	for i := 0; i < n; i++ {
		wk := &worker{fv: e.fvEvaluator, enc: st.fvEncoder, hb: e.hbtp, ck: e.ckksEvaluator}
		if i > 0 {
			wk = &worker{
				fv:  ckks_fv.IsolatedMFVEvaluator(e.fvEvaluator),
				enc: ckks_fv.NewMFVEncoder(st.params),
				hb:  e.hbtp.ShallowCopy(),
				ck:  ckks_fv.IsolatedCKKSEvaluator(e.ckksEvaluator),
			}
		}
		e.pool[i] = wk
		e.rubatoWorkers[i] = ckks_fv.RubatoWorker{Evaluator: wk.fv, Encoder: wk.enc}
	}
	logf("worker pool of %d ready", n)

	if selfCheck && n > 1 {
		if err := e.verifyWorkers(); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// verifyWorkers processes one identical word on every worker at the same time and requires bit-identical results.
// Evaluator copies that secretly share mutable state (scratch buffers, scale, ...) corrupt each other only when they
// run concurrently, and silently, so this is checked once per session on the real hardware and parameters.
func (e *sessionEngine) verifyWorkers() error {
	st := e.st
	n := len(e.pool)
	logf("self-check: processing the same word on all %d workers at once (about a minute)...", n)
	t0 := time.Now()

	sym := make([]uint32, st.params.N())
	for i := range sym {
		sym[i] = uint32(uint64(i) * 2654435761 % st.params.PlainModulus())
	}
	outs := make([][][]byte, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for k := 0; k < n; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			outs[k], errs[k] = e.processWord(e.pool[k], "convolution", e.initial[0].CopyNew().Ciphertext(), sym)
		}(k)
	}
	wg.Wait()
	if err := firstMismatch(outs, errs); err != nil {
		return fmt.Errorf("worker self-check failed (%v): concurrent workers do not agree; start the server with "+
			"--workers 1, or --selfcheck=false at your own risk: %w", time.Since(t0).Round(time.Second), err)
	}
	logf("self-check passed in %.1fs: all %d workers agree bit for bit", time.Since(t0).Seconds(), n)
	return nil
}

// applyOperation runs on CKKS slots AFTER HalfBoot (before it the data is still in polynomial coefficients,
// where slot rotations are meaningless). Values are normalised pixels m = x/127.5 - 1.
//
//	pixel       : 255 - x  <=>  m' = -m
//	convolution : 5c - (N + S + E + W): sharpen kernel [0 -1 0; -1 5 -1; 0 -1 0]; its weights sum to 1, so
//	              the affine normalisation commutes with the filter. Rotations consume no level.
func applyOperation(ev ckks_fv.CKKSEvaluator, op string, rowWidth int, ct *ckks_fv.Ciphertext) *ckks_fv.Ciphertext {
	switch op {
	case "pixel":
		return ev.MultByConstNew(ct, -1.0)
	case "convolution":
		out := ev.MultByConstNew(ct, 5.0)
		for _, k := range []int{1, -1, rowWidth, -rowWidth} {
			ev.Sub(out, ev.RotateNew(ct, k), out)
		}
		return out
	default:
		panic(fmt.Sprintf("unknown operation %q", op))
	}
}

// shrinkForTransfer drops the result to level 0 when the modulus Q0 still leaves >= 12 bits of headroom above
// the scale (values are |.| < ~10), which cuts what the client has to download by the number of levels.
func (st *staticState) shrinkForTransfer(ev ckks_fv.CKKSEvaluator, ct *ckks_fv.Ciphertext) {
	q0Bits := bits.Len64(st.params.Qi()[0])
	if lvl := ct.Level(); lvl > 0 && float64(q0Bits)-math.Log2(ct.Scale()) >= 12 {
		ev.DropLevel(ct, lvl)
	}
}

// processWord turns the keystream ciphertext of one Rubato word plus the client's symmetric ciphertext into two
// serialised CKKS ciphertexts holding the result. It runs on one worker and never panics.
func (e *sessionEngine) processWord(wk *worker, op string, ks *ckks_fv.Ciphertext, sym []uint32) (parts [][]byte, err error) {
	defer func() {
		if r := recover(); r != nil {
			parts, err = nil, fmt.Errorf("computation failed: %v", r)
		}
	}()
	st := e.st
	t := st.params.PlainModulus()

	// FV slots -> polynomial coefficients, then to level 0 (HalfBoot expects level 0).
	ksw := wk.fv.SlotsToCoeffs(ks, st.stcModDown)
	if lvl := ksw.Level(); lvl > 0 {
		wk.fv.ModSwitchMany(ksw, ksw, lvl)
	}

	// Client's symmetric ciphertext (coefficient order) -> trivial FV ciphertext (c0 = Delta*c, c1 = 0).
	ptRt := ckks_fv.NewPlaintextRingT(st.params)
	dst := ptRt.Value()[0].Coeffs[0]
	for i, v := range sym {
		if uint64(v) >= t {
			return nil, fmt.Errorf("value %d is not reduced modulo t", i)
		}
		dst[i] = uint64(v)
	}
	pt := ckks_fv.NewPlaintextFVLvl(st.params, 0)
	wk.enc.FVScaleUp(ptRt, pt)
	ct := ckks_fv.NewCiphertextFVLvl(st.params, 1, 0)
	ct.Value()[0] = pt.Value()[0].CopyNew()

	// Transcipher: remove the keystream, reinterpret as CKKS (scale from the benchmark formula).
	wk.fv.Sub(ct, ksw, ct)
	wk.fv.TransformToNTT(ct, ct)
	ct.SetScale(st.hbInputScale)

	// HalfBoot without repack: ct0 carries coefficients [0, N/2), ct1 carries [N/2, N), as CKKS slots.
	ct0, ct1 := wk.hb.HalfBoot(ct, false)

	parts = make([][]byte, 2)
	for h, c := range []*ckks_fv.Ciphertext{ct0, ct1} {
		res := applyOperation(wk.ck, op, e.rowWidth, c)
		st.shrinkForTransfer(wk.ck, res)
		b, err := common.MarshalCiphertext(res)
		if err != nil {
			return nil, err
		}
		parts[h] = b
	}
	return parts, nil
}

// computeBatch transciphers one batch (OutputSize words x N values) and applies op. The keystream is computed on
// all workers, then the independent words are processed concurrently; emit is still called in word order with
// the two serialised CKKS ciphertexts (first and second half of the N values) of each finished word.
func (e *sessionEngine) computeBatch(op string, salt []byte, batch int, words [][]uint32,
	emit func(word int, parts [][]byte) error) (err error) {

	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("computation failed: %v", r)
		}
	}()

	st := e.st
	outputSize := st.cfg.OutputSize
	t0 := time.Now()

	// Offline phase: homomorphic Rubato keystream for all N slots, spread over the worker pool. It starts from
	// the cached initial states, so no Reset is needed.
	logf("batch %d: generating the FV keystream for %d slots on %d worker(s)...", batch, len(e.nonces), len(e.pool))
	ks := ckks_fv.RubatoCryptParallel(e.rubato, e.initial, e.rubatoWorkers, e.nonces,
		common.Counter(salt, batch), e.kCt, st.rubatoModDown)
	logf("batch %d: keystream ready in %.1fs", batch, time.Since(t0).Seconds())

	// Online phase: one task per word.
	return runOrdered(len(e.pool), outputSize,
		func(k, w int) ([][]byte, error) {
			tw := time.Now()
			kw := ks[w]
			ks[w] = nil
			parts, err := e.processWord(e.pool[k], op, kw, words[w])
			if err == nil {
				logf("batch %d: word %d/%d done in %.1fs (worker %d)", batch, w+1, outputSize, time.Since(tw).Seconds(), k)
			}
			return parts, err
		},
		emit)
}