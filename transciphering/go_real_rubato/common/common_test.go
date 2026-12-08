package common

import (
	"bytes"
	"math"
	"math/rand"
	"testing"

	"github.com/ldsec/lattigo/v2/ckks_fv"
)

// Known answers produced by the library's plainRubato logic (blocksize 16, no noise):
// key = 1..16, salt = 00 01 .. 07, batch = 3, slots 0 and 1.
func TestKeystreamKnownAnswer(t *testing.T) {
	cfg := GetConfig()
	key := make([]uint64, 16)
	for i := range key {
		key[i] = uint64(i + 1)
	}
	salt := []byte{0, 1, 2, 3, 4, 5, 6, 7}
	ks := Keystreams(cfg, key, salt, 3, 2, false)
	want := [][]uint64{
		{7754041, 52006975, 31777800, 44291490, 42635918, 12778508, 60705056, 61926391, 15662995, 4665326, 62362082, 4956255},
		{56987891, 8809163, 3592011, 2823049, 65183653, 53661041, 48850230, 781886, 18462850, 1076365, 8467593, 31305602},
	}
	for slot := 0; slot < 2; slot++ {
		for w := 0; w < 12; w++ {
			if ks[w][slot] != want[slot][w] {
				t.Fatalf("slot %d word %d: got %d, want %d", slot, w, ks[w][slot], want[slot][w])
			}
		}
	}
}

func TestFraming(t *testing.T) {
	var buf bytes.Buffer
	WriteFrame(&buf, []byte("hello"))
	WriteErrorFrame(&buf, "boom")
	got, err := ReadFrame(&buf, 100)
	if err != nil || string(got) != "hello" {
		t.Fatalf("frame: %q %v", got, err)
	}
	if _, err := ReadFrame(&buf, 100); err == nil || err.Error() != "remote error: boom" {
		t.Fatalf("error frame: %v", err)
	}
	WriteFrame(&buf, make([]byte, 50))
	if _, err := ReadFrame(&buf, 10); err == nil {
		t.Fatal("oversized frame must be rejected")
	}
}

func TestCiphertextRoundTrip(t *testing.T) {
	params, _ := NewParams()
	for _, ntt := range []bool{false, true} {
		ct := ckks_fv.NewCiphertextFVLvl(params, 1, 2)
		r := rand.New(rand.NewSource(1))
		for _, p := range ct.Value() {
			for _, row := range p.Coeffs {
				for i := range row {
					row[i] = r.Uint64() >> 4
				}
			}
		}
		ct.SetScale(math.Exp2(45))
		ct.SetIsNTT(ntt)
		b, err := MarshalCiphertext(ct)
		if err != nil {
			t.Fatal(err)
		}
		back, err := UnmarshalCiphertext(params, b)
		if err != nil {
			t.Fatal(err)
		}
		if back.Scale() != ct.Scale() || back.IsNTT() != ntt || back.Level() != 2 || back.Degree() != 1 {
			t.Fatalf("metadata changed: scale %v ntt %v level %d degree %d", back.Scale(), back.IsNTT(), back.Level(), back.Degree())
		}
		for k := range ct.Value() {
			for j := range ct.Value()[k].Coeffs {
				for i, v := range ct.Value()[k].Coeffs[j] {
					if back.Value()[k].Coeffs[j][i] != v {
						t.Fatalf("coefficient mismatch at poly %d limb %d index %d", k, j, i)
					}
				}
			}
		}
		if _, err := UnmarshalCiphertext(params, b[:len(b)-5]); err == nil {
			t.Fatal("truncated ciphertext must be rejected")
		}
	}
}

// The server recovers c - keystream = Delta*m (+ Rubato noise) in polynomial order and HalfBoot then reads
// ct0 slot i <- coefficient bitrev_{L-1}(i), ct1 slot i <- bitrev_{L-1}(i) + N/2. Replaying that on the
// client's output must give back the messages.
func TestSymmetricWordRecoversMessages(t *testing.T) {
	cfg := GetConfig()
	n := 1 << cfg.LogN
	s := n / 2
	brev, brevHalf := BitReversePerm(cfg.LogN), BitReversePerm(cfg.LogN-1)
	key := make([]uint64, 16)
	for i := range key {
		key[i] = uint64(1000*i + 7)
	}
	salt := make([]byte, SaltLen)
	ks := Keystreams(cfg, key, salt, 0, n, false)

	r := rand.New(rand.NewSource(2))
	data := make([]float64, n)
	for i := range data {
		data[i] = 2*r.Float64() - 1
	}
	words := SymmetricWord(cfg, data, ks[5], brev, brevHalf)

	tt := int64(cfg.PlainModulus)
	msg := make([]float64, n)
	for p := range msg {
		d := (int64(words[p]) - int64(ks[5][brev[p]]) + tt) % tt
		if d > tt/2 {
			d -= tt
		}
		msg[p] = float64(d) / cfg.MessageScaling
	}
	for i := 0; i < s; i++ {
		if math.Abs(msg[brevHalf[i]]-data[i]) > 1/cfg.MessageScaling {
			t.Fatalf("ct0 slot %d: got %v want %v", i, msg[brevHalf[i]], data[i])
		}
		if math.Abs(msg[brevHalf[i]+s]-data[i+s]) > 1/cfg.MessageScaling {
			t.Fatalf("ct1 slot %d: got %v want %v", i, msg[brevHalf[i]+s], data[i+s])
		}
	}
}

func TestNoiseIsSmallAndNonZero(t *testing.T) {
	cfg := GetConfig()
	key := make([]uint64, 16)
	for i := range key {
		key[i] = uint64(i + 1)
	}
	salt := make([]byte, SaltLen)
	clean := Keystreams(cfg, key, salt, 0, 256, false)
	noisy := Keystreams(cfg, key, salt, 0, 256, true)
	tt := int64(cfg.PlainModulus)
	nonzero := 0
	for w := range clean {
		for i := range clean[w] {
			d := (int64(noisy[w][i]) - int64(clean[w][i]) + tt) % tt
			if d > tt/2 {
				d -= tt
			}
			if math.Abs(float64(d)) > 6*cfg.Sigma {
				t.Fatalf("noise %d exceeds the 6-sigma bound", d)
			}
			if d != 0 {
				nonzero++
			}
		}
	}
	if nonzero == 0 {
		t.Fatal("noise is missing")
	}
}