// rubato_server - evaluation server of the Rubato -> CKKS (RtF) transciphering service.
//
// The server only ever holds PUBLIC material of a client: its public key, relinearisation key, rotation keys
// and the FV encryption of the Rubato key. It cannot decrypt anything. The client holds the secret key,
// encrypts with real Rubato and decrypts the returned CKKS ciphertexts itself.
//
// HTTP API (binary bodies, optional bearer token, optional TLS):
//
//	GET    /v1/config                                  protocol constants + parameter fingerprint
//	POST   /v1/sessions            {"row_width":34}    -> {"session", "galois_elements", ...}
//	GET    /v1/sessions/{id}                           upload / readiness status
//	PUT    /v1/sessions/{id}/public-key                rlwe public key
//	PUT    /v1/sessions/{id}/relin-key                 relinearisation key
//	POST   /v1/sessions/{id}/rotation-keys             stream of [galEl u64 BE][frame: switching key] (resumable)
//	PUT    /v1/sessions/{id}/rubato-key                stream of ciphertext frames: FV encryption of the Rubato key
//	POST   /v1/sessions/{id}/finalize                  builds evaluators + half-bootstrapper (slow)
//	POST   /v1/sessions/{id}/batches/{n}?op=pixel      salt | 12*N uint32 LE  ->  24 ciphertext frames + info frame
//	DELETE /v1/sessions/{id}
package main

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"

	"go_real_rubato/common"

	"github.com/ldsec/lattigo/v2/ckks_fv"
	"github.com/ldsec/lattigo/v2/rlwe"
)

const (
	maxPublicKeyBytes = 1 << 29 // 512 MiB (a public key is ~30 MB)
	maxRelinKeyBytes  = 1 << 31 // 2 GiB   (~350 MB)
	maxRotKeyBytes    = 1 << 30 // 1 GiB   (~176 MB each)
	maxCiphertextByte = 1 << 30
)

// numWorkers is the size of the worker pool used for the keystream and for processing the words of a batch.
var numWorkers = 4

// selfCheck makes session setup verify that all workers produce identical results (see verifyWorkers).
var selfCheck = true

func logf(format string, a ...interface{}) {
	fmt.Fprintf(os.Stderr, time.Now().Format("15:04:05 ")+format+"\n", a...)
}

type session struct {
	id       string
	rowWidth int
	required map[uint64]struct{}
	created  time.Time

	mu     sync.Mutex
	state  string // "uploading" | "finalizing" | "ready"
	pk     *ckks_fv.PublicKey
	rlk    *ckks_fv.RelinearizationKey
	rtks   *ckks_fv.RotationKeySet
	kCt    []*ckks_fv.Ciphertext
	engine *sessionEngine
}

type server struct {
	st          *staticState
	token       string
	maxSessions int

	mu        sync.Mutex
	sessions  map[string]*session
	computeMu sync.Mutex // one batch at a time: a batch needs tens of GB of working memory
}

// ----------------------------------------------------------------------------
// helpers
// ----------------------------------------------------------------------------

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func httpError(w http.ResponseWriter, status int, format string, a ...interface{}) {
	writeJSON(w, status, map[string]string{"error": fmt.Sprintf(format, a...)})
}

func safely(f func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("malformed data: %v", r)
		}
	}()
	return f()
}

func (s *server) wrap(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.token != "" {
			got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if subtle.ConstantTimeCompare([]byte(got), []byte(s.token)) != 1 {
				httpError(w, http.StatusUnauthorized, "missing or wrong bearer token")
				return
			}
		}
		defer func() {
			if rec := recover(); rec != nil {
				logf("PANIC in %s %s: %v\n%s", r.Method, r.URL.Path, rec, debug.Stack())
				httpError(w, http.StatusInternalServerError, "internal error: %v", rec)
			}
		}()
		h(w, r)
	}
}

func (s *server) lookup(w http.ResponseWriter, r *http.Request) *session {
	s.mu.Lock()
	sess := s.sessions[r.PathValue("id")]
	s.mu.Unlock()
	if sess == nil {
		httpError(w, http.StatusNotFound, "unknown session")
	}
	return sess
}

// ----------------------------------------------------------------------------
// handlers
// ----------------------------------------------------------------------------

func (s *server) handleConfig(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.st.cfg)
}

func (s *server) handleCreate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		RowWidth int `json:"row_width"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		httpError(w, http.StatusBadRequest, "bad request: %v", err)
		return
	}
	n := s.st.params.N()
	if req.RowWidth < 3 || req.RowWidth*req.RowWidth > n/2 {
		httpError(w, http.StatusBadRequest, "row_width %d does not fit in %d slots", req.RowWidth, n/2)
		return
	}

	s.mu.Lock()
	if len(s.sessions) >= s.maxSessions {
		s.mu.Unlock()
		httpError(w, http.StatusConflict,
			"%d session(s) already hold evaluation keys; DELETE one first (each takes tens of GB)", len(s.sessions))
		return
	}
	var raw [16]byte
	if _, err := rand.Read(raw[:]); err != nil {
		s.mu.Unlock()
		panic(err)
	}
	galEls := s.st.requiredGaloisElements(req.RowWidth)
	sess := &session{
		id:       hex.EncodeToString(raw[:]),
		rowWidth: req.RowWidth,
		required: make(map[uint64]struct{}, len(galEls)),
		created:  time.Now(),
		state:    "uploading",
		rtks:     &ckks_fv.RotationKeySet{},
	}
	sess.rtks.Keys = make(map[uint64]*rlwe.SwitchingKey)
	for _, g := range galEls {
		sess.required[g] = struct{}{}
	}
	s.sessions[sess.id] = sess
	s.mu.Unlock()

	logf("session %s created (row_width %d, %d rotation keys required)", sess.id, req.RowWidth, len(galEls))
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"session":         sess.id,
		"galois_elements": galEls,
		"fingerprint":     s.st.cfg.Fingerprint,
	})
}

func (sess *session) status() map[string]interface{} {
	sess.mu.Lock()
	defer sess.mu.Unlock()
	return map[string]interface{}{
		"state":                  sess.state,
		"row_width":              sess.rowWidth,
		"has_public_key":         sess.pk != nil,
		"has_relin_key":          sess.rlk != nil,
		"has_rubato_key":         sess.kCt != nil,
		"rotation_keys_received": len(sess.rtks.Keys),
		"rotation_keys_required": len(sess.required),
	}
}

func (s *server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if sess := s.lookup(w, r); sess != nil {
		writeJSON(w, http.StatusOK, sess.status())
	}
}

func (s *server) uploadable(w http.ResponseWriter, sess *session) bool {
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if sess.state != "uploading" {
		httpError(w, http.StatusConflict, "session is %s; keys can no longer be changed", sess.state)
		return false
	}
	return true
}

func (s *server) handlePublicKey(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil || !s.uploadable(w, sess) {
		return
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxPublicKeyBytes))
	if err != nil {
		httpError(w, http.StatusBadRequest, "reading body: %v", err)
		return
	}
	pk := &ckks_fv.PublicKey{}
	if err := safely(func() error { return pk.UnmarshalBinary(data) }); err != nil {
		httpError(w, http.StatusBadRequest, "%v", err)
		return
	}
	sess.mu.Lock()
	sess.pk = pk
	sess.mu.Unlock()
	logf("session %s: public key received (%d bytes)", sess.id, len(data))
	writeJSON(w, http.StatusOK, map[string]int{"bytes": len(data)})
}

func (s *server) handleRelinKey(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil || !s.uploadable(w, sess) {
		return
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRelinKeyBytes))
	if err != nil {
		httpError(w, http.StatusBadRequest, "reading body: %v", err)
		return
	}
	rlk := &ckks_fv.RelinearizationKey{}
	if err := safely(func() error { return rlk.UnmarshalBinary(data) }); err != nil {
		httpError(w, http.StatusBadRequest, "%v", err)
		return
	}
	sess.mu.Lock()
	sess.rlk = rlk
	sess.mu.Unlock()
	logf("session %s: relinearisation key received (%d bytes)", sess.id, len(data))
	writeJSON(w, http.StatusOK, map[string]int{"bytes": len(data)})
}

// handleRotationKeys consumes a stream of keys one by one so neither side ever holds a second copy of the
// whole key set; it can be called repeatedly (resumable upload).
func (s *server) handleRotationKeys(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil || !s.uploadable(w, sess) {
		return
	}
	body := r.Body
	received, total := 0, 0
	for {
		var hdr [8]byte
		if _, err := io.ReadFull(body, hdr[:]); err != nil {
			if err == io.EOF {
				break
			}
			httpError(w, http.StatusBadRequest, "reading key header: %v", err)
			return
		}
		galEl := binary.BigEndian.Uint64(hdr[:])
		if received >= 2*len(sess.required) {
			httpError(w, http.StatusBadRequest, "too many key frames in one upload")
			return
		}
		if _, ok := sess.required[galEl]; !ok {
			httpError(w, http.StatusBadRequest, "Galois element %d is not required by this session", galEl)
			return
		}
		b, err := common.ReadFrame(body, maxRotKeyBytes)
		if err != nil {
			httpError(w, http.StatusBadRequest, "reading key %d: %v", galEl, err)
			return
		}
		sw := new(rlwe.SwitchingKey)
		if err := safely(func() error { return sw.UnmarshalBinary(b) }); err != nil {
			httpError(w, http.StatusBadRequest, "key %d: %v", galEl, err)
			return
		}
		sess.mu.Lock()
		sess.rtks.Keys[galEl] = sw
		sess.mu.Unlock()
		received++
		total += len(b)
	}
	st := sess.status()
	logf("session %s: %d rotation keys received (%.1f MB), %v/%v present", sess.id, received,
		float64(total)/1e6, st["rotation_keys_received"], st["rotation_keys_required"])
	writeJSON(w, http.StatusOK, st)
}

func (s *server) handleRubatoKey(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil || !s.uploadable(w, sess) {
		return
	}
	var kCt []*ckks_fv.Ciphertext
	total := 0
	for {
		b, err := common.ReadFrame(r.Body, maxCiphertextByte)
		if err == io.EOF {
			break
		}
		if err != nil {
			httpError(w, http.StatusBadRequest, "reading key ciphertext %d: %v", len(kCt), err)
			return
		}
		ct, err := common.UnmarshalCiphertext(s.st.params, b)
		if err != nil {
			httpError(w, http.StatusBadRequest, "key ciphertext %d: %v", len(kCt), err)
			return
		}
		kCt = append(kCt, ct)
		total += len(b)
	}
	if len(kCt) != s.st.cfg.Blocksize {
		httpError(w, http.StatusBadRequest, "got %d key ciphertexts, expected %d", len(kCt), s.st.cfg.Blocksize)
		return
	}
	sess.mu.Lock()
	sess.kCt = kCt
	sess.mu.Unlock()
	logf("session %s: FV-encrypted Rubato key received (%d bytes)", sess.id, total)
	writeJSON(w, http.StatusOK, map[string]int{"bytes": total})
}

func (s *server) handleFinalize(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil {
		return
	}
	sess.mu.Lock()
	switch {
	case sess.state == "ready":
		sess.mu.Unlock()
		writeJSON(w, http.StatusOK, sess.status())
		return
	case sess.state == "finalizing":
		sess.mu.Unlock()
		httpError(w, http.StatusConflict, "session is already being finalized")
		return
	case sess.pk == nil || sess.rlk == nil || sess.kCt == nil:
		sess.mu.Unlock()
		httpError(w, http.StatusConflict, "public key, relinearisation key and Rubato key must be uploaded first")
		return
	case len(sess.rtks.Keys) < len(sess.required):
		missing := len(sess.required) - len(sess.rtks.Keys)
		sess.mu.Unlock()
		httpError(w, http.StatusConflict, "%d rotation keys are still missing", missing)
		return
	}
	sess.state = "finalizing"
	pk, rlk, rtks, kCt := sess.pk, sess.rlk, sess.rtks, sess.kCt
	sess.mu.Unlock()

	logf("session %s: finalizing...", sess.id)
	t0 := time.Now()
	eng, err := s.st.buildSession(pk, rlk, rtks, kCt, sess.rowWidth)

	sess.mu.Lock()
	if err != nil {
		sess.state = "uploading"
		sess.mu.Unlock()
		logf("session %s: finalize failed: %v", sess.id, err)
		httpError(w, http.StatusInternalServerError, "%v", err)
		return
	}
	sess.engine, sess.state = eng, "ready"
	sess.mu.Unlock()
	logf("session %s: ready after %.1fs", sess.id, time.Since(t0).Seconds())
	writeJSON(w, http.StatusOK, sess.status())
}

func (s *server) handleCompute(w http.ResponseWriter, r *http.Request) {
	sess := s.lookup(w, r)
	if sess == nil {
		return
	}
	batch, err := strconv.Atoi(r.PathValue("index"))
	if err != nil || batch < 0 {
		httpError(w, http.StatusBadRequest, "bad batch index")
		return
	}
	op := r.URL.Query().Get("op")
	if op != "pixel" && op != "convolution" {
		httpError(w, http.StatusBadRequest, "op must be pixel or convolution")
		return
	}
	sess.mu.Lock()
	eng, state := sess.engine, sess.state
	sess.mu.Unlock()
	if state != "ready" || eng == nil {
		httpError(w, http.StatusConflict, "session is %s, not ready", state)
		return
	}

	cfg := s.st.cfg
	n := s.st.params.N()
	want := common.SaltLen + cfg.OutputSize*n*4
	buf := make([]byte, want)
	body := http.MaxBytesReader(w, r.Body, int64(want)+1)
	if _, err := io.ReadFull(body, buf); err != nil {
		httpError(w, http.StatusBadRequest, "expected %d body bytes: %v", want, err)
		return
	}
	if _, err := body.Read(make([]byte, 1)); err != io.EOF {
		httpError(w, http.StatusBadRequest, "request body is longer than %d bytes", want)
		return
	}
	salt := buf[:common.SaltLen]
	words := make([][]uint32, cfg.OutputSize)
	for k := range words {
		words[k] = make([]uint32, n)
		off := common.SaltLen + k*n*4
		for i := range words[k] {
			words[k][i] = binary.LittleEndian.Uint32(buf[off+4*i:])
		}
	}

	s.computeMu.Lock()
	defer s.computeMu.Unlock()

	w.Header().Set("Content-Type", "application/octet-stream")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}

	t0 := time.Now()
	err = eng.computeBatch(op, salt, batch, words, func(word int, parts [][]byte) error {
		for _, p := range parts {
			if err := common.WriteFrame(w, p); err != nil {
				return err
			}
		}
		flush()
		return nil
	})
	if err != nil {
		logf("session %s batch %d failed: %v", sess.id, batch, err)
		common.WriteErrorFrame(w, err.Error())
		flush()
		return
	}
	info, _ := json.Marshal(map[string]float64{"server_seconds": time.Since(t0).Seconds()})
	common.WriteFrame(w, info)
	flush()
	logf("session %s batch %d done in %.1fs", sess.id, batch, time.Since(t0).Seconds())
	debug.FreeOSMemory()
}

func (s *server) handleDelete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	s.mu.Lock()
	_, ok := s.sessions[id]
	delete(s.sessions, id)
	s.mu.Unlock()
	if !ok {
		httpError(w, http.StatusNotFound, "unknown session")
		return
	}
	debug.FreeOSMemory()
	logf("session %s deleted", id)
	writeJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

// ----------------------------------------------------------------------------

func main() {
	addr := flag.String("addr", ":8443", "listen address")
	token := flag.String("token", os.Getenv("RUBATO_TOKEN"), "bearer token clients must present (or env RUBATO_TOKEN)")
	certFile := flag.String("tls-cert", "", "TLS certificate (PEM); with --tls-key enables HTTPS")
	keyFile := flag.String("tls-key", "", "TLS private key (PEM)")
	maxSessions := flag.Int("max-sessions", 1, "sessions held at once (each holds ~11+ GB of evaluation keys)")
	workers := flag.Int("workers", 4, "parallel workers for the keystream and the 12 words of a batch (each needs ~2-5 GB of RAM)")
	check := flag.Bool("selfcheck", true, "at session setup, verify that all workers agree bit for bit (adds about a minute; recommended)")
	flag.Parse()
	numWorkers = *workers
	selfCheck = *check
	logf("using %d worker(s); %d CPU thread(s) visible (GOMAXPROCS=%d)", numWorkers, runtime.NumCPU(), runtime.GOMAXPROCS(0))

	if (*certFile == "") != (*keyFile == "") {
		fmt.Fprintln(os.Stderr, "--tls-cert and --tls-key must be given together")
		os.Exit(2)
	}
	if *token == "" && *certFile == "" {
		logf("WARNING: no --token and no TLS: anyone who can reach %s can upload keys and use this server", *addr)
	}

	s := &server{st: newStaticState(), token: *token, maxSessions: *maxSessions, sessions: map[string]*session{}}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/config", s.wrap(s.handleConfig))
	mux.HandleFunc("POST /v1/sessions", s.wrap(s.handleCreate))
	mux.HandleFunc("GET /v1/sessions/{id}", s.wrap(s.handleStatus))
	mux.HandleFunc("PUT /v1/sessions/{id}/public-key", s.wrap(s.handlePublicKey))
	mux.HandleFunc("PUT /v1/sessions/{id}/relin-key", s.wrap(s.handleRelinKey))
	mux.HandleFunc("POST /v1/sessions/{id}/rotation-keys", s.wrap(s.handleRotationKeys))
	mux.HandleFunc("PUT /v1/sessions/{id}/rubato-key", s.wrap(s.handleRubatoKey))
	mux.HandleFunc("POST /v1/sessions/{id}/finalize", s.wrap(s.handleFinalize))
	mux.HandleFunc("POST /v1/sessions/{id}/batches/{index}", s.wrap(s.handleCompute))
	mux.HandleFunc("DELETE /v1/sessions/{id}", s.wrap(s.handleDelete))

	// No Read/WriteTimeout: key uploads and batches legitimately run for minutes.
	srv := &http.Server{Addr: *addr, Handler: mux, ReadHeaderTimeout: 30 * time.Second, IdleTimeout: 15 * time.Minute}
	logf("listening on %s (tls=%v, auth=%v)", *addr, *certFile != "", *token != "")
	var err error
	if *certFile != "" {
		err = srv.ListenAndServeTLS(*certFile, *keyFile)
	} else {
		err = srv.ListenAndServe()
	}
	logf("server stopped: %v", err)
	os.Exit(1)
}