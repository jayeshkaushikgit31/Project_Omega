// rubato_transcipher - Rubato -> CKKS transciphering server (MT-PRO / RtF framework)
//
// Pipeline per batch (this mirrors BenchmarkRtFRubato in ckks_fv/RtF_bench_test.go):
//
//	offline : Rubato keystream under FV for N slots -> SlotsToCoeffs -> ModSwitch to level 0
//	online  : (client symmetric ciphertext) - (FV keystream) -> NTT -> HalfBoot (FV -> CKKS)
//	then    : pixel inversion / 4-neighbour sharpen on the CKKS slots, decrypt, return floats
//
// One batch = 12 Rubato output words (Rubato128S: blocksize 16 - 4) x N values, i.e. 12 FV ciphertexts,
// each of which becomes 2 CKKS ciphertexts (ct0 = first N/2 values, ct1 = last N/2 values).
//
// Usage:
//
//	rubato_transcipher --config                       print protocol constants (cheap, no key generation)
//	rubato_transcipher --ks-check < req.json          print noise-free plaintext keystream (validates the Python port)
//	rubato_transcipher --row-width 34 < request.json  serve one request (stdout = JSON lines, stderr = log)
package main

import (
	"bufio"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/ldsec/lattigo/v2/ckks_fv"
	"golang.org/x/crypto/sha3"
)

// Rubato128S: blocksize 16, 5 rounds, 12 output words.
const rubatoParamIndex = ckks_fv.RUBATO128S

// ----------------------------------------------------------------------------
// Wire protocol
// ----------------------------------------------------------------------------

// BatchIn carries one batch of symmetric ciphertexts: one base64 string per Rubato output word,
// each encoding N little-endian uint32 values in [0, t) in *polynomial coefficient order*.
type BatchIn struct {
	Index int      `json:"index"`
	Words []string `json:"words"`
}

type Request struct {
	Operation string    `json:"operation"` // "pixel" (inversion) or "convolution" (sharpen)
	RowWidth  int       `json:"row_width"` // tile size + 2 (padded row stride inside a packed tile)
	Key       []uint64  `json:"key"`       // DEMO ONLY: real RtF sends EncKey(key) under the server's FV public key
	Salt      string    `json:"salt"`      // hex, 8 bytes; public. counter = salt || LE64(batch index)
	Batches   []BatchIn `json:"batches"`
}

// BatchOut carries the decrypted result: one base64 string per word, N little-endian float32 values.
type BatchOut struct {
	Type      string   `json:"type"`
	Index     int      `json:"index"`
	Words     []string `json:"words"`
	BatchTime float64  `json:"batch_time"`
}

type Done struct {
	Type       string  `json:"type"`
	ServerTime float64 `json:"server_time"`
	WireBytes  int     `json:"wire_bytes"`
}

// ----------------------------------------------------------------------------
// Global crypto state
// ----------------------------------------------------------------------------

var (
	params        *ckks_fv.Parameters
	hbtp          *ckks_fv.HalfBootstrapper
	fvEncoder     ckks_fv.MFVEncoder
	fvEncryptor   ckks_fv.MFVEncryptor
	fvEvaluator   ckks_fv.MFVEvaluator
	ckksEncoder   ckks_fv.CKKSEncoder
	ckksDecryptor ckks_fv.CKKSDecryptor
	ckksEvaluator ckks_fv.CKKSEvaluator
	rubatoCipher  ckks_fv.MFVRubato

	rubatoModDown []int   // per-round modulus switching for the FV keystream (tuned table from the library)
	stcModDown    []int   // per-matrix modulus switching for SlotsToCoeffs (tuned table, radix 2)
	hbInputScale  float64 // exact power of two the FV ciphertext must carry when entering HalfBoot
)

func logf(format string, a ...interface{}) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
}

func checkErr(err error) {
	if err != nil {
		panic(err)
	}
}

// initCrypto follows the setup of RtF_bench_test.go exactly. Deviating from it (different LogFVSlots,
// StC radix, ModDown tables, scale formula, HalfBoot repack flag) silently breaks correctness.
func initCrypto(rowWidth int) {
	logf("[Go] Initializing 128-bit crypto (this takes a while: key generation)...")
	t0 := time.Now()

	rp := ckks_fv.RubatoParams[rubatoParamIndex]
	hbtpParams := ckks_fv.RtFRubatoParams[0] // "128af": full-coefficient data encoding

	var err error
	params, err = hbtpParams.Params()
	checkErr(err)
	params.SetPlainModulus(rp.PlainModulus)
	params.SetLogFVSlots(params.LogN()) // N FV slots (NOT LogN-1)

	messageScaling := float64(params.PlainModulus()) / hbtpParams.MessageRatio
	hbInputScale = math.Exp2(math.Round(math.Log2(float64(params.Qi()[0]) / float64(params.PlainModulus()) * messageScaling)))

	// Tuned modulus-switching schedules for Rubato128S + RtF param 128af + radix-2 StC.
	rubatoModDown = ckks_fv.RubatoModDownParams[rubatoParamIndex].CipherModDown
	stcModDown = ckks_fv.RubatoModDownParams[rubatoParamIndex].StCModDown

	kgen := ckks_fv.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairSparse(hbtpParams.H)

	fvEncoder = ckks_fv.NewMFVEncoder(params)
	ckksEncoder = ckks_fv.NewCKKSEncoder(params)
	fvEncryptor = ckks_fv.NewMFVEncryptorFromPk(params, pk)
	ckksDecryptor = ckks_fv.NewCKKSDecryptor(params, sk)

	rotationsHalfBoot := kgen.GenRotationIndexesForHalfBoot(params.LogSlots(), hbtpParams)

	// GenSlotToCoeffMatFV only special-cases radix 0 and 2; any other value (e.g. 4) silently becomes
	// radix 1, the DEEPEST factorisation. 2 is the value the shipped ModDown tables are tuned for.
	pDcds := fvEncoder.GenSlotToCoeffMatFV(2)
	rotationsStC := kgen.GenRotationIndexesForSlotsToCoeffsMat(pDcds)

	// The sharpen kernel [0 -1 0; -1 5 -1; 0 -1 0] only needs the 4 axis neighbours.
	convRotations := []int{1, -1, rowWidth, -rowWidth}

	rotations := make([]int, 0, len(rotationsHalfBoot)+len(rotationsStC)+len(convRotations))
	rotations = append(rotations, rotationsHalfBoot...)
	rotations = append(rotations, rotationsStC...)
	rotations = append(rotations, convRotations...)

	rotkeys := kgen.GenRotationKeysForRotations(rotations, true, sk)
	rlk := kgen.GenRelinearizationKey(sk)

	hbtp, err = ckks_fv.NewHalfBootstrapper(params, hbtpParams, ckks_fv.BootstrappingKey{Rlk: rlk, Rtks: rotkeys})
	checkErr(err)

	evalKey := ckks_fv.EvaluationKey{Rlk: rlk, Rtks: rotkeys}
	fvEvaluator = ckks_fv.NewMFVEvaluator(params, evalKey, pDcds)
	ckksEvaluator = ckks_fv.NewCKKSEvaluator(params, evalKey)

	// nbInitModDown = rubatoModDown[0]  (NOT 0): the ModDown schedule starts with a modulus switch of the key ciphertexts.
	rubatoCipher = ckks_fv.NewMFVRubato(rubatoParamIndex, params, fvEncoder, fvEncryptor, fvEvaluator, rubatoModDown[0])

	logf("[Go] Crypto initialized in %.1fs (N=%d, FV slots=%d, CKKS slots=%d, message scaling=%.1f)",
		time.Since(t0).Seconds(), params.N(), params.FVSlots(), params.Slots(), messageScaling)
}

// ----------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------

// makeCounter: 16 bytes = 8-byte public session salt || LE64(batch index). The (nonce, counter) pair must
// never repeat under one key, so the client picks a fresh random salt for every run.
func makeCounter(salt []byte, batchIndex int) []byte {
	c := make([]byte, 16)
	copy(c[:8], salt)
	binary.LittleEndian.PutUint64(c[8:], uint64(batchIndex))
	return c
}

// makeNonces: slot i uses nonce LE64(i), so every one of the N FV slots gets its own keystream block.
func makeNonces(n int) [][]byte {
	nonces := make([][]byte, n)
	for i := range nonces {
		nonces[i] = make([]byte, 8)
		binary.LittleEndian.PutUint64(nonces[i], uint64(i))
	}
	return nonces
}

func decodeWord(s string, n int, t uint64) ([]uint64, error) {
	raw, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, err
	}
	if len(raw) != 4*n {
		return nil, fmt.Errorf("word has %d bytes, expected %d", len(raw), 4*n)
	}
	out := make([]uint64, n)
	for i := range out {
		out[i] = uint64(binary.LittleEndian.Uint32(raw[4*i:])) % t
	}
	return out, nil
}

func encodeFloats(vals []float32) string {
	raw := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
	}
	return base64.StdEncoding.EncodeToString(raw)
}

// decryptReal decrypts a CKKS ciphertext and returns the real parts of its slots (sanitised).
func decryptReal(ct *ckks_fv.Ciphertext) []float32 {
	pt := ckksDecryptor.DecryptNew(ct)
	vals := ckksEncoder.DecodeComplex(pt, params.LogSlots())
	out := make([]float32, len(vals))
	for i, v := range vals {
		r := real(v)
		if math.IsNaN(r) || math.IsInf(r, 0) {
			r = 0
		}
		out[i] = float32(r)
	}
	return out
}

// applyOperation runs on CKKS slots AFTER HalfBoot (before it the data is still in polynomial
// coefficients, where slot rotations are meaningless). Values are normalised pixels m = x/127.5 - 1.
//
//	pixel       : 255 - x  <=>  m' = -m                      (integer constant: no level, no rescale)
//	convolution : 5c - (N + S + E + W) with 4 rotations        (kernel weights sum to 1, so the affine
//	              normalisation commutes with the filter)
//
// Rotations do not consume levels, so no second bootstrap is needed.
func applyOperation(op string, ct *ckks_fv.Ciphertext, rowWidth int) *ckks_fv.Ciphertext {
	switch op {
	case "pixel":
		return ckksEvaluator.MultByConstNew(ct, -1.0)
	case "convolution":
		out := ckksEvaluator.MultByConstNew(ct, 5.0)
		for _, k := range []int{1, -1, rowWidth, -rowWidth} {
			ckksEvaluator.Sub(out, ckksEvaluator.RotateNew(ct, k), out)
		}
		return out
	default:
		panic(fmt.Sprintf("unknown operation %q", op))
	}
}

// ----------------------------------------------------------------------------
// One batch = 12 FV keystream ciphertexts = 12 x N packed values
// ----------------------------------------------------------------------------

func processBatch(op string, rowWidth int, salt []byte, b BatchIn, kCt []*ckks_fv.Ciphertext,
	nonces [][]byte, outputSize int) BatchOut {

	t0 := time.Now()
	t := params.PlainModulus()
	n := params.N()
	half := n / 2

	if len(b.Words) != outputSize {
		panic(fmt.Sprintf("batch %d has %d words, expected %d", b.Index, len(b.Words), outputSize))
	}

	// Offline: homomorphic Rubato keystream. Crypt() consumes its internal state, so Reset() first.
	logf("[Go] batch %d: generating FV keystream for %d slots...", b.Index, len(nonces))
	rubatoCipher.Reset(rubatoModDown[0])
	ks := rubatoCipher.Crypt(nonces, makeCounter(salt, b.Index), kCt, rubatoModDown)
	logf("[Go] batch %d: keystream ready in %.1fs", b.Index, time.Since(t0).Seconds())

	words := make([]string, outputSize)
	for w := 0; w < outputSize; w++ {
		tw := time.Now()

		// FV slots -> polynomial coefficients, then drop to level 0 (HalfBoot expects level 0).
		ksw := fvEvaluator.SlotsToCoeffs(ks[w], stcModDown)
		if lvl := ksw.Level(); lvl > 0 {
			fvEvaluator.ModSwitchMany(ksw, ksw, lvl)
		}
		ks[w] = nil

		// Client ciphertext (already in coefficient order) -> trivial FV ciphertext (c0 = Delta*c, c1 = 0).
		sym, err := decodeWord(b.Words[w], n, t)
		checkErr(err)
		ptRt := ckks_fv.NewPlaintextRingT(params)
		copy(ptRt.Value()[0].Coeffs[0], sym)
		pt := ckks_fv.NewPlaintextFVLvl(params, 0)
		fvEncoder.FVScaleUp(ptRt, pt)
		ct := ckks_fv.NewCiphertextFVLvl(params, 1, 0)
		ct.Value()[0] = pt.Value()[0].CopyNew()

		// Transcipher: remove the keystream, reinterpret as CKKS (scale from the benchmark formula).
		fvEvaluator.Sub(ct, ksw, ct)
		fvEvaluator.TransformToNTT(ct, ct)
		ct.SetScale(hbInputScale)

		// HalfBoot without repack: ct0 holds coefficients [0, N/2), ct1 holds [N/2, N), as CKKS slots.
		ct0, ct1 := hbtp.HalfBoot(ct, false)

		vals := make([]float32, n)
		for h, c := range []*ckks_fv.Ciphertext{ct0, ct1} {
			part := decryptReal(applyOperation(op, c, rowWidth))
			if len(part) != half {
				panic(fmt.Sprintf("decoded %d slots, expected %d", len(part), half))
			}
			copy(vals[h*half:], part)
		}
		words[w] = encodeFloats(vals)

		runtime.GC()
		logf("[Go] batch %d: word %d/%d done in %.1fs", b.Index, w+1, outputSize, time.Since(tw).Seconds())
	}

	return BatchOut{Type: "batch", Index: b.Index, Words: words, BatchTime: time.Since(t0).Seconds()}
}

func serve(req *Request, protoOut *bufio.Writer) error {
	rp := ckks_fv.RubatoParams[rubatoParamIndex]
	outputSize := rp.Blocksize - 4

	if req.Operation != "pixel" && req.Operation != "convolution" {
		return fmt.Errorf("unknown operation %q", req.Operation)
	}
	if len(req.Key) != rp.Blocksize {
		return fmt.Errorf("key has %d words, expected %d", len(req.Key), rp.Blocksize)
	}
	salt, err := hex.DecodeString(req.Salt)
	if err != nil || len(salt) != 8 {
		return fmt.Errorf("salt must be 8 bytes of hex")
	}

	start := time.Now()
	wireBytes := 0

	// DEMO: the server learns the Rubato key in the clear. In the real RtF protocol the client sends
	// FV-encrypted key words (EncKey run client-side under the server's FV public key).
	kCt := rubatoCipher.EncKey(req.Key)
	nonces := makeNonces(params.FVSlots())

	enc := json.NewEncoder(protoOut)
	for bi := range req.Batches {
		b := req.Batches[bi]
		for _, w := range b.Words {
			wireBytes += len(w)
		}
		logf("[Go] ===== batch %d/%d =====", bi+1, len(req.Batches))
		out := processBatch(req.Operation, req.RowWidth, salt, b, kCt, nonces, outputSize)
		req.Batches[bi].Words = nil // release the request payload

		if err := enc.Encode(out); err != nil {
			return err
		}
		if err := protoOut.Flush(); err != nil {
			return err
		}
		debug.FreeOSMemory()
	}

	if err := enc.Encode(Done{Type: "done", ServerTime: time.Since(start).Seconds(), WireBytes: wireBytes}); err != nil {
		return err
	}
	return protoOut.Flush()
}

// ----------------------------------------------------------------------------
// --config and --ks-check helpers (no key generation, start instantly)
// ----------------------------------------------------------------------------

func printConfig() {
	rp := ckks_fv.RubatoParams[rubatoParamIndex]
	hp := ckks_fv.RtFRubatoParams[0]
	cfg := map[string]interface{}{
		"plain_modulus":   rp.PlainModulus,
		"blocksize":       rp.Blocksize,
		"output_size":     rp.Blocksize - 4,
		"num_round":       rp.NumRound,
		"sigma":           rp.Sigma,
		"log_n":           int(hp.LogN),
		"message_ratio":   hp.MessageRatio,
		"message_scaling": float64(rp.PlainModulus) / hp.MessageRatio,
	}
	if err := json.NewEncoder(os.Stdout).Encode(cfg); err != nil {
		panic(err)
	}
}

type KsCheckRequest struct {
	Key   []uint64 `json:"key"`
	Salt  string   `json:"salt"`
	Batch int      `json:"batch"`
	Slots int      `json:"slots"`
}

func rubatoLinLayer16(state []uint64, t uint64) {
	buf := make([]uint64, 16)
	for row := 0; row < 4; row++ {
		for col := 0; col < 4; col++ {
			v := 2*state[row*4+col] + 3*state[((row+1)%4)*4+col] + state[((row+2)%4)*4+col] + state[((row+3)%4)*4+col]
			buf[row*4+col] = v % t
		}
	}
	for row := 0; row < 4; row++ {
		for col := 0; col < 4; col++ {
			v := 2*buf[row*4+col] + 3*buf[row*4+(col+1)%4] + buf[row*4+(col+2)%4] + buf[row*4+(col+3)%4]
			state[row*4+col] = v % t
		}
	}
}

func rubatoFeistel16(state []uint64, t uint64) {
	buf := make([]uint64, 16)
	copy(buf, state)
	for i := 1; i < 16; i++ {
		state[i] = (buf[i] + buf[i-1]*buf[i-1]) % t
	}
}

// plainRubatoNoNoise is the library's plainRubato (RtF_bench_test.go) for blocksize 16 without the
// Gaussian noise, so that the Python client's keystream can be compared bit for bit.
func plainRubatoNoNoise(numRound int, nonce, counter []byte, key []uint64, t uint64) []uint64 {
	const blocksize = 16
	xof := sha3.NewShake256()
	xof.Write(nonce)
	xof.Write(counter)

	rks := make([][]uint64, numRound+1)
	for r := 0; r <= numRound; r++ {
		rks[r] = make([]uint64, blocksize)
		for i := 0; i < blocksize; i++ {
			rks[r][i] = ckks_fv.SampleZqx(xof, t) * key[i] % t
		}
	}

	state := make([]uint64, blocksize)
	for i := range state {
		state[i] = (uint64(i+1) + rks[0][i]) % t
	}
	for r := 1; r < numRound; r++ {
		rubatoLinLayer16(state, t)
		rubatoFeistel16(state, t)
		for i := range state {
			state[i] = (state[i] + rks[r][i]) % t
		}
	}
	rubatoLinLayer16(state, t)
	rubatoFeistel16(state, t)
	rubatoLinLayer16(state, t)
	for i := range state {
		state[i] = (state[i] + rks[numRound][i]) % t
	}
	return state[:blocksize-4]
}

func runKsCheck() {
	var r KsCheckRequest
	checkErr(json.NewDecoder(os.Stdin).Decode(&r))
	rp := ckks_fv.RubatoParams[rubatoParamIndex]
	salt, err := hex.DecodeString(r.Salt)
	if err != nil || len(salt) != 8 {
		panic("salt must be 8 bytes of hex")
	}
	counter := makeCounter(salt, r.Batch)
	nonces := makeNonces(r.Slots)
	out := make([][]uint64, r.Slots)
	for i := range out {
		out[i] = plainRubatoNoNoise(rp.NumRound, nonces[i], counter, r.Key, rp.PlainModulus)
	}
	checkErr(json.NewEncoder(os.Stdout).Encode(map[string]interface{}{"keystream": out}))
}

// ----------------------------------------------------------------------------

func main() {
	configOnly := flag.Bool("config", false, "print protocol constants as JSON and exit (no key generation)")
	ksCheck := flag.Bool("ks-check", false, "read a JSON request on stdin, print the noise-free plaintext keystream, exit")
	rowWidth := flag.Int("row-width", 34, "padded tile width (tile size + 2); must match the client")
	flag.Parse()

	if *configOnly {
		printConfig()
		return
	}
	if *ksCheck {
		runKsCheck()
		return
	}

	// Protocol stream = JSON lines on the ORIGINAL stdout. Anything the library prints with fmt.Print*
	// would corrupt it, so redirect os.Stdout to stderr for the rest of the process.
	protoOut := bufio.NewWriterSize(os.Stdout, 1<<20)
	os.Stdout = os.Stderr

	defer func() {
		if r := recover(); r != nil {
			fmt.Fprintf(os.Stderr, "[Go] PANIC: %v\n%s\n", r, debug.Stack())
			os.Exit(1)
		}
	}()

	initCrypto(*rowWidth)

	logf("[Go] Waiting for request on stdin...")
	decoder := json.NewDecoder(bufio.NewReaderSize(os.Stdin, 1<<22))
	var req Request
	if err := decoder.Decode(&req); err != nil {
		fmt.Fprintf(os.Stderr, "[Go] Error decoding input: %v\n", err)
		os.Exit(1)
	}
	if req.RowWidth != *rowWidth {
		fmt.Fprintf(os.Stderr, "[Go] request row_width %d != --row-width %d (rotation keys were generated for the latter)\n",
			req.RowWidth, *rowWidth)
		os.Exit(1)
	}
	logf("[Go] Received %d batch(es), operation=%s", len(req.Batches), req.Operation)

	if err := serve(&req, protoOut); err != nil {
		fmt.Fprintf(os.Stderr, "[Go] Error: %v\n", err)
		os.Exit(1)
	}
	logf("[Go] Done.")
}