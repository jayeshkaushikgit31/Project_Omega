// rubato_client - the client side of the Rubato -> CKKS (RtF) transciphering service.
//
// This process owns ALL secrets: the CKKS/FV secret key and the Rubato key. It
//
//  1. generates (once, kept in --state-dir) the secret key and public key,
//  2. sets up a server session: uploads the public key, relinearisation key and the rotation keys (streamed one
//     at a time) plus the Rubato key encrypted under its own FV public key,
//  3. encrypts the normalised pixels with a real Rubato128S (library Gaussian noise) and sends only the
//     symmetric ciphertexts,
//  4. receives CKKS ciphertexts and decrypts them locally.
//
// The server never sees the secret key, the Rubato key or any plaintext.
//
// Input  (--in)  : raw little-endian float64, shape (batches, 12, N): messages in [-1,1], slot order
// Output (--out) : raw little-endian float32, shape (batches, 12, N)
package main

import (
	"bytes"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/big"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go_real_rubato/common"

	"github.com/ldsec/lattigo/v2/ckks_fv"
)

func logf(format string, a ...interface{}) {
	fmt.Fprintf(os.Stderr, time.Now().Format("15:04:05 ")+format+"\n", a...)
}

// ----------------------------------------------------------------------------
// HTTP plumbing with real byte counters
// ----------------------------------------------------------------------------

type countingRC struct {
	io.ReadCloser
	n *int64
}

func (c *countingRC) Read(p []byte) (int, error) {
	n, err := c.ReadCloser.Read(p)
	atomic.AddInt64(c.n, int64(n))
	return n, err
}

type api struct {
	base  string
	token string
	hc    *http.Client
	up    int64 // request body bytes sent
	down  int64 // response body bytes received
}

func newAPI(base, token, caFile string) (*api, error) {
	tr := &http.Transport{DisableCompression: true, MaxIdleConns: 4, IdleConnTimeout: 10 * time.Minute}
	if caFile != "" {
		pem, err := os.ReadFile(caFile)
		if err != nil {
			return nil, err
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("no certificates in %s", caFile)
		}
		tr.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	}
	// No overall timeout: key uploads and batches take minutes.
	return &api{base: strings.TrimRight(base, "/"), token: token, hc: &http.Client{Transport: tr}}, nil
}

// do sends a request. contentLength < 0 means unknown (chunked).
func (a *api) do(method, path string, body io.Reader, contentLength int64) (*http.Response, error) {
	var reqBody io.Reader
	if body != nil {
		rc, ok := body.(io.ReadCloser)
		if !ok {
			rc = io.NopCloser(body)
		}
		reqBody = &countingRC{rc, &a.up}
	}
	req, err := http.NewRequest(method, a.base+path, reqBody)
	if err != nil {
		return nil, err
	}
	if body != nil && contentLength >= 0 {
		req.ContentLength = contentLength
	}
	if a.token != "" {
		req.Header.Set("Authorization", "Bearer "+a.token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
	}
	resp, err := a.hc.Do(req)
	if err != nil {
		return nil, err
	}
	resp.Body = &countingRC{resp.Body, &a.down}
	return resp, nil
}

// statusError is an HTTP-level refusal (as opposed to a connection failure).
type statusError struct {
	code int
	msg  string
}

func (e *statusError) Error() string { return e.msg }

func checkOK(resp *http.Response) error {
	if resp.StatusCode == http.StatusOK {
		return nil
	}
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	resp.Body.Close()
	return &statusError{resp.StatusCode, fmt.Sprintf("server returned %s: %s", resp.Status, strings.TrimSpace(string(b)))}
}

func (a *api) jsonCall(method, path string, in, out interface{}) error {
	var body io.Reader
	length := int64(-1)
	if in != nil {
		b, _ := json.Marshal(in)
		body, length = strings.NewReader(string(b)), int64(len(b))
	}
	resp, err := a.do(method, path, body, length)
	if err != nil {
		return err
	}
	if err := checkOK(resp); err != nil {
		return err
	}
	defer resp.Body.Close()
	if out == nil {
		_, err = io.Copy(io.Discard, resp.Body)
		return err
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// stream uploads a body produced on the fly (chunked), so large key sets are never held in memory twice.
func (a *api) stream(method, path string, produce func(w io.Writer) error, out interface{}) error {
	pr, pw := io.Pipe()
	go func() { pw.CloseWithError(produce(pw)) }()
	resp, err := a.do(method, path, pr, -1)
	if err != nil {
		pr.CloseWithError(err)
		return err
	}
	if err := checkOK(resp); err != nil {
		pr.CloseWithError(err)
		return err
	}
	defer resp.Body.Close()
	if out == nil {
		_, err = io.Copy(io.Discard, resp.Body)
		return err
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// ----------------------------------------------------------------------------
// Client state: secret key, public key, Rubato key, session
// ----------------------------------------------------------------------------

type client struct {
	cfg    common.Config
	api    *api
	params *ckks_fv.Parameters
	hp     *ckks_fv.HalfBootParameters

	stateDir string
	sk       *ckks_fv.SecretKey
	pk       *ckks_fv.PublicKey
	key      []uint64 // Rubato key, never leaves this process in the clear

	rowWidth int
	workers  int
	st       Stats
}

// Stats are written as JSON for the Python front-end; every byte count is measured on the wire.
type Stats struct {
	SessionReused    bool    `json:"session_reused"`
	SetupSeconds     float64 `json:"setup_seconds"`
	KeyGenSeconds    float64 `json:"keygen_seconds"`
	FinalizeSeconds  float64 `json:"finalize_seconds"`
	PublicKeyBytes   int64   `json:"public_key_bytes"`
	RelinKeyBytes    int64   `json:"relin_key_bytes"`
	RotationKeyBytes int64   `json:"rotation_key_bytes"`
	RotationKeyCount int     `json:"rotation_key_count"`
	RubatoKeyBytes   int64   `json:"rubato_key_bytes"`
	SetupUploadBytes int64   `json:"setup_upload_bytes"`
	Batches          int     `json:"batches"`
	EncryptSeconds   float64 `json:"encrypt_seconds"`
	ComputeSeconds   float64 `json:"compute_seconds"`
	ServerSeconds    float64 `json:"server_seconds"`
	DecryptSeconds   float64 `json:"decrypt_seconds"`
	ComputeUpBytes   int64   `json:"compute_upload_bytes"`
	ComputeDownBytes int64   `json:"compute_download_bytes"`
	SymmetricCtBytes int64   `json:"symmetric_ciphertext_bytes"`
	ResultCtBytes    int64   `json:"result_ciphertext_bytes"`
}

func writeFileAtomic(path string, data []byte, mode os.FileMode) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, mode); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (c *client) loadOrCreateKeys() error {
	skPath := filepath.Join(c.stateDir, "sk.bin")
	pkPath := filepath.Join(c.stateDir, "pk.bin")
	keyPath := filepath.Join(c.stateDir, "rubato_key.json")

	skB, err1 := os.ReadFile(skPath)
	pkB, err2 := os.ReadFile(pkPath)
	keyB, err3 := os.ReadFile(keyPath)
	if err1 == nil && err2 == nil && err3 == nil {
		c.sk, c.pk = &ckks_fv.SecretKey{}, &ckks_fv.PublicKey{}
		var kf struct {
			Key []uint64 `json:"key"`
		}
		if err := c.sk.UnmarshalBinary(skB); err != nil {
			return fmt.Errorf("%s: %v", skPath, err)
		}
		if err := c.pk.UnmarshalBinary(pkB); err != nil {
			return fmt.Errorf("%s: %v", pkPath, err)
		}
		if err := json.Unmarshal(keyB, &kf); err != nil || len(kf.Key) != c.cfg.Blocksize {
			return fmt.Errorf("%s is corrupt", keyPath)
		}
		c.key = kf.Key
		logf("loaded secret key and Rubato key from %s", c.stateDir)
		return nil
	}

	logf("generating a new secret key, public key and Rubato key...")
	t0 := time.Now()
	kgen := ckks_fv.NewKeyGenerator(c.params)
	c.sk, c.pk = kgen.GenKeyPairSparse(c.hp.H)

	c.key = make([]uint64, c.cfg.Blocksize)
	for i := range c.key {
		v, err := rand.Int(rand.Reader, new(big.Int).SetUint64(c.cfg.PlainModulus-1))
		if err != nil {
			return err
		}
		c.key[i] = v.Uint64() + 1 // uniform in [1, t)
	}

	if err := os.MkdirAll(c.stateDir, 0o700); err != nil {
		return err
	}
	b, err := c.sk.MarshalBinary()
	if err != nil {
		return err
	}
	if err := writeFileAtomic(skPath, b, 0o600); err != nil {
		return err
	}
	if b, err = c.pk.MarshalBinary(); err != nil {
		return err
	}
	if err := writeFileAtomic(pkPath, b, 0o644); err != nil {
		return err
	}
	kb, _ := json.Marshal(map[string][]uint64{"key": c.key})
	if err := writeFileAtomic(keyPath, kb, 0o600); err != nil {
		return err
	}
	c.st.KeyGenSeconds = time.Since(t0).Seconds()
	logf("keys generated in %.1fs and stored in %s (sk.bin and rubato_key.json are secret)", c.st.KeyGenSeconds, c.stateDir)
	// Keys changed: any stored session belongs to the old keys.
	os.Remove(filepath.Join(c.stateDir, "session.json"))
	return nil
}

type sessionFile struct {
	Server      string `json:"server"`
	Session     string `json:"session"`
	Fingerprint string `json:"fingerprint"`
	RowWidth    int    `json:"row_width"`
}

func (c *client) sessionPath() string { return filepath.Join(c.stateDir, "session.json") }

// ensureSession reuses a ready server session if there is one (skipping the upload of tens of GB of keys),
// otherwise creates and fully uploads a new one.
func (c *client) ensureSession(server string, forceNew bool) (string, error) {
	var sf sessionFile
	if b, err := os.ReadFile(c.sessionPath()); err == nil && json.Unmarshal(b, &sf) == nil {
		if !forceNew && sf.Server == server && sf.Fingerprint == c.cfg.Fingerprint && sf.RowWidth == c.rowWidth {
			var status struct {
				State string `json:"state"`
			}
			if err := c.api.jsonCall("GET", "/v1/sessions/"+sf.Session, nil, &status); err == nil && status.State == "ready" {
				logf("reusing ready session %s", sf.Session)
				c.st.SessionReused = true
				return sf.Session, nil
			}
		}
		// Stale or unwanted: free the server's memory before building a new one.
		c.api.jsonCall("DELETE", "/v1/sessions/"+sf.Session, nil, nil)
		os.Remove(c.sessionPath())
	}

	id, err := c.setupSession()
	if err != nil {
		return "", err
	}
	b, _ := json.Marshal(sessionFile{Server: server, Session: id, Fingerprint: c.cfg.Fingerprint, RowWidth: c.rowWidth})
	if err := writeFileAtomic(c.sessionPath(), b, 0o600); err != nil {
		return "", err
	}
	return id, nil
}

func (c *client) setupSession() (string, error) {
	t0 := time.Now()
	up0 := atomic.LoadInt64(&c.api.up)

	var created struct {
		Session        string   `json:"session"`
		GaloisElements []uint64 `json:"galois_elements"`
		Fingerprint    string   `json:"fingerprint"`
	}
	if err := c.api.jsonCall("POST", "/v1/sessions", map[string]int{"row_width": c.rowWidth}, &created); err != nil {
		return "", err
	}
	id := created.Session
	base := "/v1/sessions/" + id
	logf("session %s: server needs %d rotation keys", id, len(created.GaloisElements))

	// 1. public key
	b, err := c.pk.MarshalBinary()
	if err != nil {
		return "", err
	}
	c.st.PublicKeyBytes = int64(len(b))
	if err := c.api.stream("PUT", base+"/public-key", func(w io.Writer) error { _, e := w.Write(b); return e }, nil); err != nil {
		return "", fmt.Errorf("uploading public key: %w", err)
	}

	// 2. relinearisation key
	kgen := ckks_fv.NewKeyGenerator(c.params)
	logf("generating and uploading the relinearisation key...")
	rlk := kgen.GenRelinearizationKey(c.sk)
	if b, err = rlk.MarshalBinary(); err != nil {
		return "", err
	}
	c.st.RelinKeyBytes = int64(len(b))
	if err := c.api.stream("PUT", base+"/relin-key", func(w io.Writer) error { _, e := w.Write(b); return e }, nil); err != nil {
		return "", fmt.Errorf("uploading relinearisation key: %w", err)
	}
	b, rlk = nil, nil

	// 3. rotation keys: generated by a small worker pool and streamed one key at a time
	logf("generating and streaming %d rotation keys with %d worker(s)...", len(created.GaloisElements), c.workers)
	tk := time.Now()
	err = c.api.stream("POST", base+"/rotation-keys", func(w io.Writer) error {
		return c.produceRotationKeys(w, created.GaloisElements)
	}, nil)
	if err != nil {
		return "", fmt.Errorf("uploading rotation keys: %w", err)
	}
	c.st.RotationKeyCount = len(created.GaloisElements)
	logf("rotation keys uploaded in %.1fs (%.2f GB)", time.Since(tk).Seconds(), float64(c.st.RotationKeyBytes)/1e9)

	// 4. Rubato key, encrypted under our own FV public key
	logf("encrypting the Rubato key under the FV public key and uploading it...")
	enc := ckks_fv.NewMFVEncryptorFromPk(c.params, c.pk)
	encoder := ckks_fv.NewMFVEncoder(c.params)
	slots := c.params.FVSlots()
	err = c.api.stream("PUT", base+"/rubato-key", func(w io.Writer) error {
		for i := 0; i < c.cfg.Blocksize; i++ {
			dup := make([]uint64, slots)
			for j := range dup {
				dup[j] = c.key[i]
			}
			pt := ckks_fv.NewPlaintextFV(c.params)
			encoder.EncodeUintSmall(dup, pt)
			cb, err := common.MarshalCiphertext(enc.EncryptNew(pt))
			if err != nil {
				return err
			}
			c.st.RubatoKeyBytes += int64(len(cb))
			if err := common.WriteFrame(w, cb); err != nil {
				return err
			}
		}
		return nil
	}, nil)
	if err != nil {
		return "", fmt.Errorf("uploading the encrypted Rubato key: %w", err)
	}

	// 5. server builds its evaluators
	logf("asking the server to finalize the session (builds the half-bootstrapper; takes a while)...")
	tf := time.Now()
	if err := c.api.jsonCall("POST", base+"/finalize", nil, nil); err != nil {
		return "", fmt.Errorf("finalize: %w", err)
	}
	c.st.FinalizeSeconds = time.Since(tf).Seconds()
	c.st.SetupSeconds = time.Since(t0).Seconds()
	c.st.SetupUploadBytes = atomic.LoadInt64(&c.api.up) - up0
	logf("session ready: setup took %.1fs, %.2f GB uploaded", c.st.SetupSeconds, float64(c.st.SetupUploadBytes)/1e9)
	return id, nil
}

func (c *client) produceRotationKeys(w io.Writer, galEls []uint64) error {
	type item struct {
		gal uint64
		b   []byte
		err error
	}
	jobs := make(chan uint64)
	results := make(chan item, c.workers)
	var wg sync.WaitGroup
	for i := 0; i < c.workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			kg := ckks_fv.NewKeyGenerator(c.params) // one generator per worker: they own their buffers
			for g := range jobs {
				rk := kg.GenRotationKeys([]uint64{g}, c.sk)
				b, err := rk.Keys[g].MarshalBinary()
				results <- item{g, b, err}
			}
		}()
	}
	go func() {
		for _, g := range galEls {
			jobs <- g
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()

	done := 0
	start := time.Now()
	for it := range results {
		if it.err != nil {
			go func() {
				for range results {
				}
			}()
			return it.err
		}
		var hdr [8]byte
		binary.BigEndian.PutUint64(hdr[:], it.gal)
		if _, err := w.Write(hdr[:]); err != nil {
			go func() {
				for range results {
				}
			}()
			return err
		}
		if err := common.WriteFrame(w, it.b); err != nil {
			go func() {
				for range results {
				}
			}()
			return err
		}
		c.st.RotationKeyBytes += int64(len(it.b))
		done++
		if done%10 == 0 || done == len(galEls) {
			logf("  rotation keys: %d/%d (%.0fs)", done, len(galEls), time.Since(start).Seconds())
		}
	}
	return nil
}

// ----------------------------------------------------------------------------
// Encrypt / compute / decrypt
// ----------------------------------------------------------------------------

func (c *client) run(sessionID, op, inPath, outPath string) error {
	cfg := c.cfg
	n := 1 << cfg.LogN
	s := n / 2
	perBatch := int64(cfg.OutputSize * n * 8)

	in, err := os.Open(inPath)
	if err != nil {
		return err
	}
	defer in.Close()
	fi, err := in.Stat()
	if err != nil {
		return err
	}
	if fi.Size() == 0 || fi.Size()%perBatch != 0 {
		return fmt.Errorf("%s has %d bytes, which is not a multiple of one batch (%d bytes = %d words x %d float64)",
			inPath, fi.Size(), perBatch, cfg.OutputSize, n)
	}
	nBatches := int(fi.Size() / perBatch)
	c.st.Batches = nBatches

	out, err := os.Create(outPath)
	if err != nil {
		return err
	}
	defer out.Close()

	salt := make([]byte, common.SaltLen)
	if _, err := rand.Read(salt); err != nil { // fresh per run: (nonce, counter) must never repeat under one key
		return err
	}
	brev, brevHalf := common.BitReversePerm(cfg.LogN), common.BitReversePerm(cfg.LogN-1)
	decryptor := ckks_fv.NewCKKSDecryptor(c.params, c.sk)
	encoder := ckks_fv.NewCKKSEncoder(c.params)

	rawIn := make([]byte, perBatch)
	data := make([]float64, cfg.OutputSize*n)
	up0, down0 := atomic.LoadInt64(&c.api.up), atomic.LoadInt64(&c.api.down)

	for b := 0; b < nBatches; b++ {
		if _, err := io.ReadFull(in, rawIn); err != nil {
			return err
		}
		for i := range data {
			v := math.Float64frombits(binary.LittleEndian.Uint64(rawIn[8*i:]))
			if math.IsNaN(v) || math.Abs(v) > 1+1e-9 {
				return fmt.Errorf("message %d of batch %d is %v; RtF needs messages in [-1, 1]", i, b, v)
			}
			data[i] = v
		}

		// --- real Rubato encryption (all N slots, noise included) ---
		te := time.Now()
		ks := common.Keystreams(cfg, c.key, salt, b, n, true)
		body := make([]byte, common.SaltLen+cfg.OutputSize*n*4)
		copy(body, salt)
		for w := 0; w < cfg.OutputSize; w++ {
			words := common.SymmetricWord(cfg, data[w*n:(w+1)*n], ks[w], brev, brevHalf)
			off := common.SaltLen + w*n*4
			for i, v := range words {
				binary.LittleEndian.PutUint32(body[off+4*i:], v)
			}
		}
		c.st.EncryptSeconds += time.Since(te).Seconds()
		c.st.SymmetricCtBytes += int64(len(body))
		logf("batch %d/%d encrypted in %.1fs; sending %.1f MB", b+1, nBatches, time.Since(te).Seconds(), float64(len(body))/1e6)

		// --- server computes, we stream the CKKS ciphertexts back ---
		tc := time.Now()
		resp, err := c.api.do("POST", fmt.Sprintf("/v1/sessions/%s/batches/%d?op=%s", sessionID, b, op),
			bytes.NewReader(body), int64(len(body)))
		if err != nil {
			return err
		}
		if err := checkOK(resp); err != nil {
			return err
		}
		res := make([]float32, cfg.OutputSize*n)
		var decSeconds float64
		for w := 0; w < cfg.OutputSize; w++ {
			for h := 0; h < 2; h++ {
				frame, err := common.ReadFrame(resp.Body, 1<<30)
				if err != nil {
					resp.Body.Close()
					return fmt.Errorf("batch %d word %d: %w", b, w, err)
				}
				c.st.ResultCtBytes += int64(len(frame))
				td := time.Now()
				ct, err := common.UnmarshalCiphertext(c.params, frame)
				if err != nil {
					resp.Body.Close()
					return err
				}
				vals := encoder.DecodeComplex(decryptor.DecryptNew(ct), c.params.LogSlots())
				if len(vals) != s {
					resp.Body.Close()
					return fmt.Errorf("decoded %d slots, expected %d", len(vals), s)
				}
				for i, v := range vals {
					r := real(v)
					if math.IsNaN(r) || math.IsInf(r, 0) {
						r = 0
					}
					res[w*n+h*s+i] = float32(r)
				}
				decSeconds += time.Since(td).Seconds()
			}
			logf("  batch %d/%d: word %d/%d received", b+1, nBatches, w+1, cfg.OutputSize)
		}
		info, err := common.ReadFrame(resp.Body, 1<<16)
		resp.Body.Close()
		if err != nil {
			return err
		}
		var serverInfo struct {
			ServerSeconds float64 `json:"server_seconds"`
		}
		json.Unmarshal(info, &serverInfo)
		c.st.ServerSeconds += serverInfo.ServerSeconds
		c.st.ComputeSeconds += time.Since(tc).Seconds()
		c.st.DecryptSeconds += decSeconds

		ob := make([]byte, 4*len(res))
		for i, v := range res {
			binary.LittleEndian.PutUint32(ob[4*i:], math.Float32bits(v))
		}
		if _, err := out.Write(ob); err != nil {
			return err
		}
		logf("batch %d/%d done: server %.1fs, local decryption %.1fs", b+1, nBatches, serverInfo.ServerSeconds, decSeconds)
	}
	c.st.ComputeUpBytes = atomic.LoadInt64(&c.api.up) - up0
	c.st.ComputeDownBytes = atomic.LoadInt64(&c.api.down) - down0
	return nil
}

// ----------------------------------------------------------------------------

func waitForServer(a *api, seconds int) (common.Config, error) {
	deadline := time.Now().Add(time.Duration(seconds) * time.Second)
	for {
		var remote common.Config
		err := a.jsonCall("GET", "/v1/config", nil, &remote)
		if err == nil {
			return remote, nil
		}
		// An HTTP answer other than "not ready" (wrong token, wrong URL, ...) will not fix itself.
		var se *statusError
		if errors.As(err, &se) && se.code != http.StatusServiceUnavailable {
			return remote, err
		}
		// Likewise a certificate that cannot be verified.
		var ce *tls.CertificateVerificationError
		if errors.As(err, &ce) {
			return remote, fmt.Errorf("%w (pass --ca-file for a self-signed server certificate)", err)
		}
		if time.Now().After(deadline) {
			return remote, fmt.Errorf("server not reachable: %w", err)
		}
		logf("waiting for the server (%v)...", err)
		time.Sleep(5 * time.Second)
	}
}

func main() {
	showConfig := flag.Bool("config", false, "print protocol constants as JSON and exit")
	server := flag.String("server", "http://127.0.0.1:8443", "server base URL")
	token := flag.String("token", os.Getenv("RUBATO_TOKEN"), "bearer token (or env RUBATO_TOKEN)")
	caFile := flag.String("ca-file", "", "PEM file with the CA / self-signed certificate of an https server")
	stateDir := flag.String("state-dir", "rubato_state", "directory for the secret key, Rubato key and session id")
	inPath := flag.String("in", "", "input messages (float64 LE, batches x 12 x N)")
	outPath := flag.String("out", "", "output file (float32 LE, batches x 12 x N)")
	statsPath := flag.String("stats", "", "write run statistics as JSON to this file")
	op := flag.String("op", "convolution", "pixel | convolution")
	rowWidth := flag.Int("row-width", 34, "padded tile width (tile size + 2)")
	newSession := flag.Bool("new-session", false, "discard the stored session and upload fresh evaluation keys")
	dropSession := flag.Bool("drop-session", false, "delete the server session afterwards (frees ~20+ GB there)")
	waitSecs := flag.Int("wait", 900, "seconds to wait for the server to come up")
	workers := flag.Int("keygen-workers", 4, "parallel rotation-key generators (each holds ~200 MB per key in flight)")
	flag.Parse()

	cfg := common.GetConfig()
	if *showConfig {
		json.NewEncoder(os.Stdout).Encode(cfg)
		return
	}
	if *inPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "--in and --out are required")
		os.Exit(2)
	}
	if *op != "pixel" && *op != "convolution" {
		fmt.Fprintln(os.Stderr, "--op must be pixel or convolution")
		os.Exit(2)
	}
	if *workers < 1 {
		*workers = 1
	}
	if *workers > runtime.NumCPU() {
		*workers = runtime.NumCPU()
	}

	a, err := newAPI(*server, *token, *caFile)
	if err != nil {
		logf("ERROR: %v", err)
		os.Exit(1)
	}
	remote, err := waitForServer(a, *waitSecs)
	if err != nil {
		logf("ERROR: %v", err)
		os.Exit(1)
	}
	if remote.Fingerprint != cfg.Fingerprint || remote.PlainModulus != cfg.PlainModulus {
		logf("ERROR: the server uses different parameters (fingerprint %s, ours %s): build both from the same MT-PRO",
			remote.Fingerprint, cfg.Fingerprint)
		os.Exit(1)
	}

	params, hp := common.NewParams()
	c := &client{cfg: cfg, api: a, params: params, hp: hp, stateDir: *stateDir, rowWidth: *rowWidth, workers: *workers}

	run := func() error {
		if err := c.loadOrCreateKeys(); err != nil {
			return err
		}
		id, err := c.ensureSession(*server, *newSession)
		if err != nil {
			return err
		}
		if err := c.run(id, *op, *inPath, *outPath); err != nil {
			return err
		}
		if *dropSession {
			if err := a.jsonCall("DELETE", "/v1/sessions/"+id, nil, nil); err != nil {
				logf("warning: could not delete the session: %v", err)
			}
			os.Remove(c.sessionPath())
		}
		return nil
	}
	err = run()
	if *statsPath != "" {
		b, _ := json.MarshalIndent(c.st, "", "  ")
		os.WriteFile(*statsPath, b, 0o644)
	}
	if err != nil {
		logf("ERROR: %v", err)
		os.Exit(1)
	}
	logf("done.")
}