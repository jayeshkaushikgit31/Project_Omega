// Package common holds everything the Rubato->CKKS client and server must agree on bit for bit:
// parameters, wire framing, ciphertext serialisation and the client-side Rubato cipher.
package common

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"math"
	"runtime"
	"sync"

	"github.com/ldsec/lattigo/v2/ckks_fv"
	"github.com/ldsec/lattigo/v2/ring"
	"github.com/ldsec/lattigo/v2/utils"
	"golang.org/x/crypto/sha3"
)

// Rubato128S: blocksize 16, 5 rounds, 12 output words per block.
const RubatoParamIndex = ckks_fv.RUBATO128S

// SaltLen is the length in bytes of the public per-run salt that is part of the Rubato counter.
const SaltLen = 8

// ----------------------------------------------------------------------------
// Parameters and constants
// ----------------------------------------------------------------------------

// Config is the set of protocol constants. Both sides derive it from the library tables; the server also
// publishes it on GET /v1/config together with a fingerprint of the full parameter set, so a client built
// against a different MT-PRO checkout refuses to talk to the server instead of producing garbage.
type Config struct {
	PlainModulus   uint64  `json:"plain_modulus"`
	Blocksize      int     `json:"blocksize"`
	OutputSize     int     `json:"output_size"`
	NumRound       int     `json:"num_round"`
	Sigma          float64 `json:"sigma"`
	LogN           int     `json:"log_n"`
	MessageRatio   float64 `json:"message_ratio"`
	MessageScaling float64 `json:"message_scaling"`
	Fingerprint    string  `json:"fingerprint"`
}

// NewParams builds the 128-bit RtF parameter set exactly as RtF_bench_test.go does (full N FV slots).
func NewParams() (*ckks_fv.Parameters, *ckks_fv.HalfBootParameters) {
	rp := ckks_fv.RubatoParams[RubatoParamIndex]
	hp := ckks_fv.RtFRubatoParams[0] // "128af": full-coefficient data encoding
	params, err := hp.Params()
	if err != nil {
		panic(err)
	}
	params.SetPlainModulus(rp.PlainModulus)
	params.SetLogFVSlots(params.LogN())
	return params, hp
}

// Fingerprint identifies a parameter set (ring, moduli, plaintext modulus, FV slot count).
func Fingerprint(params *ckks_fv.Parameters) string {
	b, err := params.MarshalBinary()
	if err != nil {
		panic(err)
	}
	h := sha256.New()
	h.Write(b)
	var tmp [16]byte
	binary.LittleEndian.PutUint64(tmp[:8], params.PlainModulus())
	binary.LittleEndian.PutUint64(tmp[8:], uint64(params.LogFVSlots()))
	h.Write(tmp[:])
	return hex.EncodeToString(h.Sum(nil))[:32]
}

// GetConfig returns the protocol constants (cheap: no key material is generated).
func GetConfig() Config {
	rp := ckks_fv.RubatoParams[RubatoParamIndex]
	params, hp := NewParams()
	return Config{
		PlainModulus:   rp.PlainModulus,
		Blocksize:      rp.Blocksize,
		OutputSize:     rp.Blocksize - 4,
		NumRound:       rp.NumRound,
		Sigma:          rp.Sigma,
		LogN:           params.LogN(),
		MessageRatio:   hp.MessageRatio,
		MessageScaling: float64(rp.PlainModulus) / hp.MessageRatio,
		Fingerprint:    Fingerprint(params),
	}
}

// ----------------------------------------------------------------------------
// Framing: [8-byte big-endian length][payload]. Length 2^64-1 introduces an error message frame.
// ----------------------------------------------------------------------------

const errorFrameMarker = math.MaxUint64

func WriteFrame(w io.Writer, b []byte) error {
	var h [8]byte
	binary.BigEndian.PutUint64(h[:], uint64(len(b)))
	if _, err := w.Write(h[:]); err != nil {
		return err
	}
	_, err := w.Write(b)
	return err
}

func WriteErrorFrame(w io.Writer, msg string) error {
	var h [8]byte
	binary.BigEndian.PutUint64(h[:], errorFrameMarker)
	if _, err := w.Write(h[:]); err != nil {
		return err
	}
	return WriteFrame(w, []byte(msg))
}

// ReadFrame reads one frame; an error frame from the peer is returned as an error.
func ReadFrame(r io.Reader, maxLen uint64) ([]byte, error) {
	var h [8]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint64(h[:])
	if n == errorFrameMarker {
		msg, err := ReadFrame(r, 1<<16)
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("remote error: %s", msg)
	}
	if n > maxLen {
		return nil, fmt.Errorf("frame of %d bytes exceeds the limit of %d", n, maxLen)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

// ----------------------------------------------------------------------------
// Ciphertext serialisation (ckks_fv has none): scale | isNTT | #polys | (len | ring.Poly)*
// ----------------------------------------------------------------------------

func MarshalCiphertext(ct *ckks_fv.Ciphertext) ([]byte, error) {
	polys := ct.Value()
	if len(polys) == 0 || len(polys) > 255 {
		return nil, fmt.Errorf("cannot marshal ciphertext with %d polynomials", len(polys))
	}
	parts := make([][]byte, len(polys))
	size := 10
	for i, p := range polys {
		b, err := p.MarshalBinary()
		if err != nil {
			return nil, err
		}
		parts[i] = b
		size += 8 + len(b)
	}
	out := make([]byte, 10, size)
	binary.BigEndian.PutUint64(out[:8], math.Float64bits(ct.Scale()))
	if ct.IsNTT() {
		out[8] = 1
	}
	out[9] = byte(len(polys))
	for _, b := range parts {
		var l [8]byte
		binary.BigEndian.PutUint64(l[:], uint64(len(b)))
		out = append(out, l[:]...)
		out = append(out, b...)
	}
	return out, nil
}

// UnmarshalCiphertext validates the shape against params and never panics on malformed input.
func UnmarshalCiphertext(params *ckks_fv.Parameters, data []byte) (ct *ckks_fv.Ciphertext, err error) {
	defer func() {
		if r := recover(); r != nil {
			ct, err = nil, fmt.Errorf("malformed ciphertext: %v", r)
		}
	}()
	if len(data) < 10 {
		return nil, fmt.Errorf("ciphertext too short")
	}
	scale := math.Float64frombits(binary.BigEndian.Uint64(data[:8]))
	isNTT := data[8] == 1
	n := int(data[9])
	data = data[10:]
	if n < 1 {
		return nil, fmt.Errorf("ciphertext without polynomials")
	}
	polys := make([]*ring.Poly, n)
	for i := range polys {
		if len(data) < 8 {
			return nil, fmt.Errorf("truncated ciphertext")
		}
		l := binary.BigEndian.Uint64(data[:8])
		data = data[8:]
		if uint64(len(data)) < l {
			return nil, fmt.Errorf("truncated ciphertext polynomial")
		}
		p := new(ring.Poly)
		if err := p.UnmarshalBinary(data[:l]); err != nil {
			return nil, err
		}
		data = data[l:]
		if len(p.Coeffs) == 0 || len(p.Coeffs) > params.QiCount() || len(p.Coeffs[0]) != params.N() {
			return nil, fmt.Errorf("ciphertext polynomial does not match the parameters")
		}
		if i > 0 && len(p.Coeffs) != len(polys[0].Coeffs) {
			return nil, fmt.Errorf("ciphertext polynomials have different levels")
		}
		polys[i] = p
	}
	if len(data) != 0 {
		return nil, fmt.Errorf("trailing bytes after ciphertext")
	}
	ct = &ckks_fv.Ciphertext{Element: &ckks_fv.Element{}}
	ct.SetValue(polys)
	ct.SetScale(scale)
	ct.SetIsNTT(isNTT)
	return ct, nil
}

// ----------------------------------------------------------------------------
// Rubato128S on the client: plaintext cipher with the library's Gaussian noise
// ----------------------------------------------------------------------------

// Nonce of FV slot i. Every one of the N slots needs its own keystream block.
func Nonce(i int) []byte {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, uint64(i))
	return b
}

// Counter = 8-byte public salt || LE64(batch index). A (nonce, counter) pair must never repeat under one key,
// so the client draws a fresh random salt for every run.
func Counter(salt []byte, batch int) []byte {
	c := make([]byte, 16)
	copy(c[:SaltLen], salt)
	binary.LittleEndian.PutUint64(c[SaltLen:], uint64(batch))
	return c
}

func linLayer16(state []uint64, t uint64) {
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

func feistel16(state []uint64, t uint64) {
	buf := make([]uint64, 16)
	copy(buf, state)
	for i := 1; i < 16; i++ {
		state[i] = (buf[i] + buf[i-1]*buf[i-1]) % t
	}
}

// plainRubato is the library's plainRubato (RtF_bench_test.go) for blocksize 16. When sampler is non-nil the
// bounded discrete Gaussian noise of the cipher is added; sampler == nil is only meant for known-answer tests.
func plainRubato(cfg Config, nonce, counter []byte, key []uint64, sampler *ring.GaussianSampler) []uint64 {
	if cfg.Blocksize != 16 {
		panic("only Rubato128S (blocksize 16) is implemented")
	}
	t := cfg.PlainModulus
	xof := sha3.NewShake256()
	xof.Write(nonce)
	xof.Write(counter)

	rks := make([][]uint64, cfg.NumRound+1)
	for r := 0; r <= cfg.NumRound; r++ {
		rks[r] = make([]uint64, 16)
		for i := 0; i < 16; i++ {
			rks[r][i] = ckks_fv.SampleZqx(xof, t) * key[i] % t
		}
	}

	state := make([]uint64, 16)
	for i := range state {
		state[i] = (uint64(i+1) + rks[0][i]) % t
	}
	for r := 1; r < cfg.NumRound; r++ {
		linLayer16(state, t)
		feistel16(state, t)
		for i := range state {
			state[i] = (state[i] + rks[r][i]) % t
		}
	}
	linLayer16(state, t)
	feistel16(state, t)
	linLayer16(state, t)
	if sampler != nil && cfg.Sigma > 0 {
		sampler.AGN(state, t, cfg.Sigma, int(6*cfg.Sigma))
	}
	for i := range state {
		state[i] = (state[i] + rks[cfg.NumRound][i]) % t
	}
	return state[:16-4]
}

// Keystreams returns ks[word][slot] for slots [0, n) of one batch, computed in parallel. Each worker owns its
// own cryptographically seeded Gaussian sampler. noise=false is only for known-answer tests.
func Keystreams(cfg Config, key []uint64, salt []byte, batch, n int, noise bool) [][]uint64 {
	counter := Counter(salt, batch)
	ks := make([][]uint64, cfg.OutputSize)
	for w := range ks {
		ks[w] = make([]uint64, n)
	}
	workers := runtime.NumCPU()
	chunk := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for g := 0; g < workers; g++ {
		lo, hi := g*chunk, min(n, (g+1)*chunk)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			var sampler *ring.GaussianSampler
			if noise {
				prng, err := utils.NewPRNG()
				if err != nil {
					panic(err)
				}
				sampler = ring.NewGaussianSampler(prng)
			}
			for i := lo; i < hi; i++ {
				out := plainRubato(cfg, Nonce(i), counter, key, sampler)
				for w := range out {
					ks[w][i] = out[w]
				}
			}
		}(lo, hi)
	}
	wg.Wait()
	return ks
}

// BitReversePerm returns the bit-reversal permutation of [0, 2^bits).
func BitReversePerm(bits int) []int {
	n := 1 << bits
	rev := make([]int, n)
	for i := 0; i < n; i++ {
		r := 0
		for b := 0; b < bits; b++ {
			r |= ((i >> b) & 1) << (bits - 1 - b)
		}
		rev[i] = r
	}
	return rev
}

// SymmetricWord turns one word of normalised messages (slot order, values in [-1,1]) into the Rubato ciphertext
//
//	c = (round(m * Delta) + keystream) mod t
//
// in polynomial-coefficient order, which is what the server places into the FV plaintext polynomial.
// The index maps are the ones RtF_bench_test.go uses: message data[i] / data[i+N/2] go to coefficient
// bitrev_{L-1}(i) / bitrev_{L-1}(i)+N/2 (HalfBoot's slot order); the keystream of FV slot i sits at bitrev_L(i).
func SymmetricWord(cfg Config, data []float64, ks []uint64, brev, brevHalf []int) []uint32 {
	n := len(data)
	s := n / 2
	t := int64(cfg.PlainModulus)
	msg := make([]float64, n)
	for i := 0; i < s; i++ {
		msg[brevHalf[i]] = data[i]
		msg[brevHalf[i]+s] = data[i+s]
	}
	out := make([]uint32, n)
	for p := 0; p < n; p++ {
		v := int64(math.RoundToEven(msg[p] * cfg.MessageScaling))
		r := ((v % t) + t) % t
		out[p] = uint32((uint64(r) + ks[brev[p]]) % uint64(t))
	}
	return out
}