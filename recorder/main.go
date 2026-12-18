package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode"
)

// Config holds application settings from environment.
type Config struct {
	Addr           string
	DataDir        string
	ScriptPath     string
	StaticDir      string
	TTSDir         string
	AdminKey       string
	ConsentVersion string
	TrustProxy     string
	STTURL         string
}

func loadConfig() Config {
	get := func(key, def string) string {
		if v := os.Getenv(key); v != "" {
			return v
		}
		return def
	}
	return Config{
		Addr:           get("REC_ADDR", "127.0.0.1:7862"),
		DataDir:        get("REC_DATA", "./data"),
		ScriptPath:     get("REC_SCRIPT", "./script.tsv"),
		StaticDir:      get("REC_STATIC", "./static"),
		TTSDir:         get("REC_TTS_DIR", "./tts"),
		AdminKey:       get("REC_ADMIN_KEY", ""),
		ConsentVersion: get("REC_CONSENT_VERSION", "cc0-v1"),
		TrustProxy:     get("REC_TRUST_PROXY", "0"),
		STTURL:         os.Getenv("REC_STT_URL"),
	}
}

// Server holds shared state and configuration.
type Server struct {
	cfg       Config
	mu        sync.Mutex
	script    map[string]string
	scriptIDs []string
	speakers  map[string]*SpeakerState
	tokens    map[string]string // token -> speaker_id
	secrets   map[string]string // hmac(name, secret word) -> speaker_id
	pepper    []byte
	rl        *RateLimiter
}

type SpeakerState struct {
	ID       string
	Token    string
	Profile  map[string]interface{}
	Recorded map[string]float64 // id -> duration
	Texts    map[string]string  // id -> text as read
	Skipped  map[string]bool
	Minutes  float64
}

// RateLimiter implements a sliding window counter.
type RateLimiter struct {
	mu      sync.Mutex
	windows map[string][]time.Time
}

func NewRateLimiter() *RateLimiter {
	return &RateLimiter{windows: make(map[string][]time.Time)}
}

func (rl *RateLimiter) Allow(key string, limit int, window time.Duration) bool {
	rl.mu.Lock()
	defer rl.mu.Unlock()
	now := time.Now()
	cutoff := now.Add(-window)
	times := rl.windows[key]
	var valid []time.Time
	for _, t := range times {
		if t.After(cutoff) {
			valid = append(valid, t)
		}
	}
	if len(valid) >= limit {
		rl.windows[key] = valid
		return false
	}
	valid = append(valid, now)
	rl.windows[key] = valid
	return true
}

func (rl *RateLimiter) cleanupLoop() {
	ticker := time.NewTicker(10 * time.Minute)
	defer ticker.Stop()
	for range ticker.C {
		rl.mu.Lock()
		now := time.Now().Add(-24 * time.Hour) // prune aggressively
		for k, times := range rl.windows {
			var valid []time.Time
			for _, t := range times {
				if t.After(now) {
					valid = append(valid, t)
				}
			}
			if len(valid) == 0 {
				delete(rl.windows, k)
			} else {
				rl.windows[k] = valid
			}
		}
		rl.mu.Unlock()
	}
}

// envInt reads a positive integer setting, e.g. per-IP limits. When every visitor
// arrives through one NATed address, raise these: they then count all visitors.
func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

// envDB reads a level in dBFS (negative), e.g. REC_ROOM_MAX_DB=-55.
func envDB(name string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(name), 64); err == nil && v < 0 {
		return v
	}
	return def
}

// Noise limits. Noise makes a recording useless for TTS, so both are strict and block.
// Room check: the median 50 ms level of 5 s of silence must be below roomMaxDB (a TV, traffic
// or a fan in the room keeps the median up, where a single click does not).
// Upload: the quietest 10% of 50 ms frames (the pauses) must be below uploadMaxNoiseDB; a noisy
// take is not saved, even with force.
func roomMaxDB() float64        { return envDB("REC_ROOM_MAX_DB", -55) }
func uploadMaxNoiseDB() float64 { return envDB("REC_MAX_NOISE_DB", -50) }

func getClientIP(r *http.Request) string {
	// Behind our own reverse proxy only: use the entry that proxy appended (the
	// last one). Earlier entries come from the client and can be forged.
	if os.Getenv("REC_TRUST_PROXY") == "1" {
		if xff := r.Header.Get("X-Forwarded-For"); xff != "" {
			parts := strings.Split(xff, ",")
			return strings.TrimSpace(parts[len(parts)-1])
		}
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func hexRand(n int) string {
	b := make([]byte, n/2)
	rand.Read(b)
	return hex.EncodeToString(b)
}

func stripControl(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, s)
}

func truncateRunes(s string, n int) string {
	runes := []rune(s)
	if len(runes) > n {
		return string(runes[:n])
	}
	return s
}

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

// WAV Parsing & Processing
type wavInfo struct {
	rate     int
	channels int
	bits     int
	samples  []float64
	duration float64
	peak     float64
	rms      float64
	noiseDB  float64
}

func parseWAV(data []byte) (*wavInfo, error) {
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, errors.New("invalid WAV")
	}
	var fmtData []byte
	var dataStart, dataSize int
	offset := 12
	for offset < len(data) {
		if offset+8 > len(data) {
			break
		}
		chunkType := string(data[offset : offset+4])
		size := int(binary.LittleEndian.Uint32(data[offset+4 : offset+8]))
		offset += 8
		if offset+size > len(data) {
			if chunkType != "data" {
				return nil, errors.New("truncated chunk")
			}
			size = len(data) - offset // streaming writers leave the size unset
		}
		chunkData := data[offset : offset+size]
		if chunkType == "fmt " {
			fmtData = chunkData
		} else if chunkType == "data" {
			dataStart = offset
			dataSize = size
		}
		offset += size
		if size%2 != 0 {
			offset++ // skip padding byte
		}
	}
	if len(fmtData) < 16 || dataStart == 0 || dataSize == 0 {
		return nil, errors.New("missing fmt or data chunk")
	}
	format := int(binary.LittleEndian.Uint16(fmtData[0:2]))
	channels := int(binary.LittleEndian.Uint16(fmtData[2:4]))
	rate := int(binary.LittleEndian.Uint32(fmtData[4:8]))
	bits := int(binary.LittleEndian.Uint16(fmtData[14:16]))
	if format != 1 || (bits != 16) || (channels != 1 && channels != 2) {
		return nil, errors.New("unsupported WAV format")
	}
	if rate < 8000 || rate > 96000 {
		return nil, errors.New("unsupported sample rate")
	}

	samples := make([]float64, 0, dataSize/(bits/8))
	for i := 0; i+2 <= dataSize; i += 2 {
		val := int16(binary.LittleEndian.Uint16(data[dataStart+i : dataStart+i+2]))
		samples = append(samples, float64(val)/32768.0)
	}

	if channels == 2 {
		mono := make([]float64, len(samples)/2)
		for i := 0; i < len(mono); i++ {
			mono[i] = (samples[2*i] + samples[2*i+1]) / 2.0
		}
		samples = mono
	}

	n := float64(len(samples))
	dur := n / float64(rate)
	var peak, sumSq float64
	for _, s := range samples {
		a := math.Abs(s)
		if a > peak {
			peak = a
		}
		sumSq += s * s
	}
	rms := math.Sqrt(sumSq / n)

	// Noise: 10th percentile of 50ms frame RMS in dB
	frameSize := rate / 20
	if frameSize < 1 {
		frameSize = 1
	}
	frameDBs := frameLevels(samples, frameSize)
	if len(frameDBs) == 0 {
		return nil, fmt.Errorf("empty audio")
	}
	sort.Float64s(frameDBs)
	noiseIdx := int(float64(len(frameDBs)) * 0.1)
	if noiseIdx >= len(frameDBs) {
		noiseIdx = len(frameDBs) - 1
	}
	noiseDB := frameDBs[noiseIdx]

	return &wavInfo{
		rate:     rate,
		channels: channels,
		bits:     bits,
		samples:  samples,
		duration: dur,
		peak:     peak,
		rms:      rms,
		noiseDB:  noiseDB,
	}, nil
}

func computeMetrics(info *wavInfo) (float64, float64, float64, float64) {
	return info.duration, info.peak, 20 * math.Log10(info.rms+1e-9), info.noiseDB
}

func trimSilence(info *wavInfo) []float64 {
	rate := info.rate
	frameSize := rate / 50 // 20ms frames
	if frameSize < 1 {
		frameSize = 1
	}
	frameDBs := frameLevels(info.samples, frameSize)

	if len(frameDBs) == 0 {
		return info.samples
	}
	maxFrameDB := frameDBs[0]
	for _, v := range frameDBs {
		if v > maxFrameDB {
			maxFrameDB = v
		}
	}
	threshold := maxFrameDB - 40.0

	startIdx, endIdx := 0, len(frameDBs)-1
	for startIdx < len(frameDBs) && frameDBs[startIdx] <= threshold {
		startIdx++
	}
	for endIdx >= 0 && frameDBs[endIdx] <= threshold {
		endIdx--
	}

	if startIdx > endIdx { // all silence
		return info.samples
	}
	padding := int(0.2 * float64(rate))
	sStart := startIdx*frameSize - padding
	if sStart < 0 {
		sStart = 0
	}
	eEnd := (endIdx+1)*frameSize + padding
	if eEnd > len(info.samples) {
		eEnd = len(info.samples)
	}

	return info.samples[sStart:eEnd]
}

// frameLevels returns the RMS level in dB of consecutive frames (last partial frame included).
func frameLevels(samples []float64, frameSize int) []float64 {
	var out []float64
	for i := 0; i < len(samples); i += frameSize {
		end := i + frameSize
		if end > len(samples) {
			end = len(samples)
		}
		var sum float64
		for _, v := range samples[i:end] {
			sum += v * v
		}
		out = append(out, 20*math.Log10(math.Sqrt(sum/float64(end-i))+1e-9))
	}
	return out
}

func writeWAV(path string, samples []float64, rate int) error {
	return atomicWrite(path, wavBytes(samples, rate))
}

// wavBytes encodes mono 16-bit PCM.
func wavBytes(samples []float64, rate int) []byte {
	n := len(samples)
	buf := make([]byte, 44+2*n)
	copy(buf[0:], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:], uint32(36+2*n))
	copy(buf[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(buf[16:], 16)
	binary.LittleEndian.PutUint16(buf[20:], 1) // PCM
	binary.LittleEndian.PutUint16(buf[22:], 1) // mono
	binary.LittleEndian.PutUint32(buf[24:], uint32(rate))
	binary.LittleEndian.PutUint32(buf[28:], uint32(rate*2))
	binary.LittleEndian.PutUint16(buf[32:], 2)
	binary.LittleEndian.PutUint16(buf[34:], 16)
	copy(buf[36:], "data")
	binary.LittleEndian.PutUint32(buf[40:], uint32(2*n))
	for i, v := range samples {
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		binary.LittleEndian.PutUint16(buf[44+2*i:], uint16(int16(math.Round(v*32767))))
	}
	return buf
}

func appendLine(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0640)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(data, '\n'))
	return err
}

func atomicWrite(path string, data []byte) error {
	dir := filepath.Dir(path)
	os.MkdirAll(dir, 0750)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0640); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// STT & CER
func normalize(s string) string {
	s = strings.ToLower(s)
	var b strings.Builder
	for _, r := range s {
		if r == 'ё' {
			r = 'е'
		}
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
		} else {
			b.WriteByte(' ')
		}
	}
	return strings.Join(strings.Fields(b.String()), " ")
}

func levenshtein(a, b string) int {
	ra := []rune(a)
	rb := []rune(b)
	m, n := len(ra), len(rb)
	d := make([][]int, m+1)
	for i := range d {
		d[i] = make([]int, n+1)
	}
	for i := 0; i <= m; i++ {
		d[i][0] = i
	}
	for j := 0; j <= n; j++ {
		d[0][j] = j
	}
	for i := 1; i <= m; i++ {
		for j := 1; j <= n; j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)
		}
	}
	return d[m][n]
}

func computeCER(text, hyp string) float64 {
	nt := normalize(text)
	nh := normalize(hyp)
	if len(nt) == 0 {
		return 0
	}
	return float64(levenshtein(nt, nh)) / float64(len([]rune(nt)))
}

// Startup & Rebuild
func (s *Server) loadScript() error {
	data, err := os.ReadFile(s.cfg.ScriptPath)
	if err != nil {
		return err
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	s.script = make(map[string]string)
	for i, line := range lines {
		if i == 0 && strings.HasPrefix(line, "id\ttext") {
			continue
		}
		parts := strings.SplitN(line, "\t", 2)
		if len(parts) == 2 {
			id := strings.TrimSpace(parts[0])
			text := strings.TrimSpace(parts[1])
			s.script[id] = text
			s.scriptIDs = append(s.scriptIDs, id)
		}
	}
	return nil
}

func (s *Server) loadTokens() error {
	path := filepath.Join(s.cfg.DataDir, "tokens.json")
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			s.tokens = make(map[string]string)
			return nil
		}
		return err
	}
	return json.Unmarshal(data, &s.tokens)
}

func (s *Server) saveTokens() error {
	data, err := json.Marshal(s.tokens)
	if err != nil {
		return err
	}
	path := filepath.Join(s.cfg.DataDir, "tokens.json")
	return atomicWrite(path, data)
}

func (s *Server) rebuildState() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.speakers = make(map[string]*SpeakerState)
	spkDir := filepath.Join(s.cfg.DataDir, "speakers")
	entries, err := os.ReadDir(spkDir)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		sid := entry.Name()
		state := &SpeakerState{
			ID:       sid,
			Recorded: make(map[string]float64),
			Skipped:  make(map[string]bool),
			Texts:    make(map[string]string),
		}
		// Load profile
		pfPath := filepath.Join(spkDir, sid, "profile.json")
		if pfData, err := os.ReadFile(pfPath); err == nil {
			json.Unmarshal(pfData, &state.Profile)
		}
		// Load metadata.csv
		metaPath := filepath.Join(spkDir, sid, "metadata.csv")
		if metaData, err := os.ReadFile(metaPath); err == nil {
			for _, line := range strings.Split(strings.TrimSpace(string(metaData)), "\n") {
				parts := strings.SplitN(line, "|", 2)
				if len(parts) == 2 {
					id := strings.TrimSpace(parts[0])
					state.Recorded[id] = 0 // duration updated below
					state.Texts[id] = parts[1]
				}
			}
		}
		// Load wav durations from header
		wavsDir := filepath.Join(spkDir, sid, "wavs")
		if wavs, err := os.ReadDir(wavsDir); err == nil {
			for _, f := range wavs {
				if !strings.HasSuffix(f.Name(), ".wav") {
					continue
				}
				data, err := os.ReadFile(filepath.Join(wavsDir, f.Name()))
				if err != nil {
					continue
				}
				info, err := parseWAV(data)
				if err == nil {
					id := strings.TrimSuffix(f.Name(), ".wav")
					state.Recorded[id] = info.duration
				}
			}
		}
		// Load skips.jsonl
		skipPath := filepath.Join(spkDir, sid, "skips.jsonl")
		if skipData, err := os.ReadFile(skipPath); err == nil {
			for _, line := range strings.Split(strings.TrimSpace(string(skipData)), "\n") {
				var rec struct {
					SentenceID string `json:"sentence_id"`
				}
				if json.Unmarshal([]byte(line), &rec) == nil && rec.SentenceID != "" {
					state.Skipped[rec.SentenceID] = true
				}
			}
		}
		// Compute minutes
		var totalDur float64
		for _, d := range state.Recorded {
			totalDur += d
		}
		state.Minutes = totalDur / 60.0

		s.speakers[sid] = state
	}
	return nil
}

// Handlers
func (s *Server) handleStatic(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/" {
		http.ServeFile(w, r, filepath.Join(s.cfg.StaticDir, "index.html"))
		return
	}
	fs := http.StripPrefix("/static/", http.FileServer(http.Dir(s.cfg.StaticDir)))
	fs.ServeHTTP(w, r)
}

func (s *Server) handleScriptInfo(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]interface{}{
		"total":           len(s.scriptIDs),
		"consent_version": s.cfg.ConsentVersion,
	})
}

func (s *Server) handleSpeaker(w http.ResponseWriter, r *http.Request) {
	ip := getClientIP(r)
	if !s.rl.Allow("spk-ip:"+ip, envInt("REC_SPEAKERS_PER_IP_HOUR", 5), time.Hour) {
		writeError(w, 429, "rate limit exceeded")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 8192)
	var body struct {
		Name            string `json:"name"`
		Gender          string `json:"gender"`
		AgeRange        string `json:"age_range"`
		Dialect         string `json:"dialect"`
		Device          string `json:"device"`
		Contact         string `json:"contact"`
		ConsentVersion  string `json:"consent_version"`
		ConsentAccepted bool   `json:"consent_accepted"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeError(w, 400, "invalid JSON")
		return
	}
	if !body.ConsentAccepted || strings.TrimSpace(body.Name) == "" {
		writeError(w, 400, "consent required and name must be provided")
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	sid := "spk_" + hexRand(16)
	token := hexRand(32)
	s.tokens[token] = sid

	now := time.Now().UTC().Format(time.RFC3339)
	profile := map[string]interface{}{
		"name":            truncateRunes(stripControl(body.Name), 100),
		"gender":          truncateRunes(stripControl(body.Gender), 100),
		"age_range":       truncateRunes(stripControl(body.AgeRange), 100),
		"dialect":         truncateRunes(stripControl(body.Dialect), 100),
		"device":          truncateRunes(stripControl(body.Device), 100),
		"consent_version": body.ConsentVersion,
		"created_at":      now,
	}
	contact := map[string]string{"contact": truncateRunes(stripControl(body.Contact), 100)}
	consent := map[string]interface{}{
		"consent_version": body.ConsentVersion,
		"accepted":        true,
		"accepted_at":     now,
		"name":            profile["name"],
	}

	spkDir := filepath.Join(s.cfg.DataDir, "speakers", sid)
	os.MkdirAll(filepath.Join(spkDir, "wavs"), 0750)
	atomicWrite(filepath.Join(spkDir, "profile.json"), mustMarshal(profile))
	atomicWrite(filepath.Join(spkDir, "contact.json"), mustMarshal(contact))
	atomicWrite(filepath.Join(spkDir, "consent.json"), mustMarshal(consent))
	s.saveTokens()

	state := &SpeakerState{ID: sid, Token: token, Profile: profile, Recorded: make(map[string]float64), Skipped: make(map[string]bool), Texts: make(map[string]string)}
	s.speakers[sid] = state

	writeJSON(w, 201, map[string]string{"speaker_id": sid, "token": token})
}

func (s *Server) handleMe(w http.ResponseWriter, r *http.Request) {
	token := r.URL.Query().Get("token")
	s.mu.Lock()
	sid, ok := s.tokens[token]
	if !ok {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	st, ok := s.speakers[sid]
	s.mu.Unlock()
	if !ok {
		writeError(w, 404, "speaker not found")
		return
	}

	done := len(st.Recorded)
	nextIdx := len(s.scriptIDs)
	for i, id := range s.scriptIDs {
		if st.Recorded[id] == 0 && !st.Skipped[id] {
			nextIdx = i
			break
		}
	}

	// Remove contact from profile for response
	pf := make(map[string]interface{})
	for k, v := range st.Profile {
		if k != "contact" {
			pf[k] = v
		}
	}

	s.mu.Lock()
	hasSecret := s.hasSecret(sid)
	s.mu.Unlock()
	writeJSON(w, 200, map[string]interface{}{
		"has_secret": hasSecret,
		"speaker_id": sid,
		"profile":    pf,
		"done":       done,
		"minutes":    st.Minutes,
		"total":      len(s.scriptIDs),
		"next_index": nextIdx,
	})
}

func (s *Server) handleSentence(w http.ResponseWriter, r *http.Request) {
	token := r.URL.Query().Get("token")
	idxStr := r.URL.Query().Get("index")
	idx := 0
	if idxStr != "" {
		fmt.Sscanf(idxStr, "%d", &idx)
	}

	s.mu.Lock()
	sid, ok := s.tokens[token]
	if !ok {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	st, ok := s.speakers[sid]
	if !ok {
		s.mu.Unlock()
		writeError(w, 404, "speaker not found")
		return
	}
	total := len(s.scriptIDs)
	if idx < 0 {
		idx = 0
	}
	if idx >= total {
		idx = total - 1
		if idx < 0 {
			idx = 0
		}
	}
	id := s.scriptIDs[idx]
	text := s.script[id]
	recorded := st.Recorded[id] > 0
	s.mu.Unlock()

	resp := map[string]interface{}{
		"index":    idx,
		"id":       id,
		"text":     text,
		"total":    total,
		"recorded": recorded,
	}
	if recorded {
		resp["audio_url"] = "/api/audio?token=" + url.QueryEscape(token) + "&id=" + url.QueryEscape(id)
	}
	writeJSON(w, 200, resp)
}

// handleRecordings lists the speaker's own recordings, newest first, so they can listen to them again.
func (s *Server) handleRecordings(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	token := q.Get("token")
	offset, limit := 0, 30
	fmt.Sscanf(q.Get("offset"), "%d", &offset)
	fmt.Sscanf(q.Get("limit"), "%d", &limit)
	if offset < 0 {
		offset = 0
	}
	if limit < 1 || limit > 100 {
		limit = 30
	}
	type item struct {
		Index    int     `json:"index"`
		ID       string  `json:"id"`
		Text     string  `json:"text"`
		Seconds  float64 `json:"seconds"`
		AudioURL string  `json:"audio_url"`
		at       int64
	}
	s.mu.Lock()
	sid, ok := s.tokens[token]
	st, ok2 := s.speakers[sid]
	if !ok || !ok2 {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	items := make([]item, 0, len(st.Recorded))
	for i, id := range s.scriptIDs {
		if d := st.Recorded[id]; d > 0 {
			items = append(items, item{Index: i, ID: id, Text: s.script[id], Seconds: d,
				AudioURL: "api/audio?token=" + url.QueryEscape(token) + "&id=" + url.QueryEscape(id)})
		}
	}
	s.mu.Unlock()
	dir := filepath.Join(s.cfg.DataDir, "speakers", sid, "wavs")
	for k := range items {
		if fi, err := os.Stat(filepath.Join(dir, items[k].ID+".wav")); err == nil {
			items[k].at = fi.ModTime().UnixNano()
		}
	}
	sort.SliceStable(items, func(a, b int) bool { return items[a].at > items[b].at })
	total := len(items)
	if offset > total {
		offset = total
	}
	end := min(total, offset+limit)
	writeJSON(w, 200, map[string]interface{}{"total": total, "items": items[offset:end]})
}

func (s *Server) handleAudio(w http.ResponseWriter, r *http.Request) {
	token := r.URL.Query().Get("token")
	id := r.URL.Query().Get("id")

	s.mu.Lock()
	sid, ok := s.tokens[token]
	if !ok {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	st, ok := s.speakers[sid]
	if !ok || st.Recorded[id] == 0 {
		s.mu.Unlock()
		writeError(w, 404, "audio not found")
		return
	}
	s.mu.Unlock()

	path := filepath.Join(s.cfg.DataDir, "speakers", sid, "wavs", id+".wav")
	http.ServeFile(w, r, path)
}

func (s *Server) handleUpload(w http.ResponseWriter, r *http.Request) {
	ip := getClientIP(r)
	if !s.rl.Allow("up-ip:"+ip, envInt("REC_UPLOADS_PER_IP_HOUR", 1200), time.Hour) {
		writeError(w, 429, "upload rate limit exceeded")
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, 12<<20)
	if err := r.ParseMultipartForm(12 << 20); err != nil {
		writeError(w, 400, "invalid multipart form")
		return
	}
	defer r.MultipartForm.RemoveAll()
	token := r.FormValue("token")
	idField := r.FormValue("sentence_id")
	textField := r.FormValue("text")
	files := r.MultipartForm.File["file"]
	if len(files) == 0 {
		writeError(w, 400, "missing file")
		return
	}

	s.mu.Lock()
	sid, ok := s.tokens[token]
	if !ok {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	st, ok := s.speakers[sid]
	s.mu.Unlock()
	if !ok {
		writeError(w, 404, "speaker not found")
		return
	}
	if !s.rl.Allow("tok:"+token, 600, time.Hour) {
		writeError(w, 429, "upload rate limit exceeded")
		return
	}

	if _, exists := s.script[idField]; !exists {
		writeError(w, 400, "invalid sentence_id")
		return
	}

	fh, _ := files[0].Open()
	defer fh.Close()
	data, err := io.ReadAll(fh)
	if err != nil {
		writeError(w, 400, "failed to read file")
		return
	}

	info, err := parseWAV(data)
	if err != nil {
		writeError(w, 400, "invalid WAV format")
		return
	}

	_, peak, rmsDB, noiseDB := computeMetrics(info)
	trimmed := trimSilence(info)
	trimmedDur := float64(len(trimmed)) / float64(info.rate)

	issues := []string{}
	if trimmedDur < 1.0 {
		issues = append(issues, "too_short")
	}
	if trimmedDur > 30.0 {
		issues = append(issues, "too_long")
	}
	if peak >= 0.99 {
		issues = append(issues, "clipping")
	}
	if rmsDB < -35 {
		issues = append(issues, "too_quiet")
	}
	// The page's capture gain (the mic level screen) is baked into the file, so undo it before
	// the noise gate: boosting a weak mic with gain must not read as a noisy room. The metrics
	// logged below stay as measured.
	gainDB := 0.0
	if g, err := strconv.ParseFloat(r.FormValue("gain"), 64); err == nil && g >= 0.2 && g <= 4 {
		gainDB = 20 * math.Log10(g)
	}
	noisy := noiseDB-gainDB > uploadMaxNoiseDB()
	if noisy {
		issues = append(issues, "noisy")
	}

	text := truncateRunes(stripControl(textField), 400)
	if text == "" {
		writeError(w, 400, "text is empty or invalid")
		return
	}

	// optional STT check, before deciding to save, so a misread can block
	var cer interface{}
	hyp := ""
	if s.cfg.STTURL != "" {
		if h, ok := s.transcribe(r.Context(), wavBytes(trimmed, info.rate)); ok {
			hyp = h
			c := computeCER(text, h)
			cer = c
			if c > 0.2 {
				issues = append(issues, "mismatch")
			}
		}
	}

	okFlag := len(issues) == 0
	forced := r.FormValue("force") == "1" && !noisy // a noisy take can't be forced
	if c := r.FormValue("capture"); c != "" {       // which microphone channel the page kept (see pickChannel)
		log.Printf("upload %s capture: %.200q", idField, c)
	}
	saved := false
	if okFlag || forced {
		if err := writeWAV(filepath.Join(s.cfg.DataDir, "speakers", sid, "wavs", idField+".wav"), trimmed, info.rate); err == nil {
			saved = true
			s.mu.Lock()
			st.Recorded[idField] = trimmedDur
			st.Texts[idField] = text
			delete(st.Skipped, idField)
			total := 0.0
			ids := make([]string, 0, len(st.Recorded))
			for k, v := range st.Recorded {
				total += v
				ids = append(ids, k)
			}
			st.Minutes = total / 60.0
			sort.Strings(ids)
			var sb strings.Builder
			for _, k := range ids {
				t := st.Texts[k]
				if t == "" {
					t = s.script[k]
				}
				sb.WriteString(k + "|" + t + "\n")
			}
			atomicWrite(filepath.Join(s.cfg.DataDir, "speakers", sid, "metadata.csv"), []byte(sb.String()))
			s.mu.Unlock()
		}
	}

	checks := map[string]interface{}{
		"sentence_id": idField,
		"time":        time.Now().UTC().Format(time.RFC3339),
		"duration":    trimmedDur,
		"peak":        peak,
		"rms_db":      rmsDB,
		"noise_db":    noiseDB,
		"issues":      issues,
		"saved":       saved,
		"forced":      forced,
		"cer":         cer,
		"hyp":         hyp,
	}
	s.mu.Lock()
	appendLine(filepath.Join(s.cfg.DataDir, "speakers", sid, "checks.jsonl"), mustMarshal(checks))
	s.mu.Unlock()

	writeJSON(w, 200, map[string]interface{}{
		"saved": saved, "ok": okFlag, "issues": issues, "duration": trimmedDur,
		"peak": peak, "rms_db": rmsDB, "noise_db": noiseDB, "cer": cer, "hyp": hyp,
	})
}

// transcribe posts audio to the optional STT service ({"text": ...}).
func (s *Server) transcribe(parent context.Context, wav []byte) (string, bool) {
	ctx, cancel := context.WithTimeout(parent, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", s.cfg.STTURL, bytes.NewReader(wav))
	if err != nil {
		return "", false
	}
	req.Header.Set("Content-Type", "audio/wav")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", false
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", false
	}
	var out struct {
		Text string `json:"text"`
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 1<<16)).Decode(&out) != nil {
		return "", false
	}
	return out.Text, true
}

func trimmedWAVBytes(samples []float64, rate int) []byte {
	return wavBytes(samples, rate)
}

func (s *Server) handleSkip(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 4096)
	var body struct {
		Token      string `json:"token"`
		SentenceID string `json:"sentence_id"`
		Reason     string `json:"reason"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeError(w, 400, "invalid JSON")
		return
	}

	s.mu.Lock()
	sid, ok := s.tokens[body.Token]
	if !ok {
		s.mu.Unlock()
		writeError(w, 403, "invalid token")
		return
	}
	st, ok := s.speakers[sid]
	if !ok {
		s.mu.Unlock()
		writeError(w, 404, "speaker not found")
		return
	}
	if _, exists := s.script[body.SentenceID]; !exists {
		s.mu.Unlock()
		writeError(w, 400, "invalid sentence_id")
		return
	}
	st.Skipped[body.SentenceID] = true
	reason := truncateRunes(stripControl(body.Reason), 200)
	checks := map[string]interface{}{
		"sentence_id": body.SentenceID,
		"reason":      reason,
		"time":        time.Now().UTC().Format(time.RFC3339),
	}
	s.mu.Unlock()

	s.mu.Lock()
	appendLine(filepath.Join(s.cfg.DataDir, "speakers", sid, "skips.jsonl"), mustMarshal(checks))
	s.mu.Unlock()
	writeJSON(w, 200, map[string]bool{"ok": true})
}

func (s *Server) handleMicCheck(w http.ResponseWriter, r *http.Request) {
	ip := getClientIP(r)
	if !s.rl.Allow("mic-ip:"+ip, envInt("REC_MICCHECKS_PER_IP_HOUR", 60), time.Hour) {
		writeError(w, 429, "rate limit exceeded")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 4<<20)
	if err := r.ParseMultipartForm(4 << 20); err != nil {
		writeError(w, 400, "invalid form")
		return
	}
	files := r.MultipartForm.File["file"]
	if len(files) == 0 {
		writeError(w, 400, "missing file")
		return
	}

	fh, _ := files[0].Open()
	defer fh.Close()
	data, err := io.ReadAll(fh)
	if err != nil {
		writeError(w, 400, "read error")
		return
	}

	info, err := parseWAV(data)
	if err != nil {
		writeError(w, 400, "invalid WAV")
		return
	}
	_, _, rmsDB, _ := computeMetrics(info)
	frames := frameLevels(info.samples, info.rate/20) // rate is at least 8000
	sort.Float64s(frames)
	median := frames[len(frames)/2]

	limit := roomMaxDB()
	verdict := "noisy"
	if median < limit-10 {
		verdict = "quiet_room"
	} else if median < limit {
		verdict = "ok"
	}

	writeJSON(w, 200, map[string]interface{}{
		"noise_db": median,
		"limit_db": limit,
		"pass":     verdict != "noisy",
		"peak":     info.peak,
		"rms_db":   rmsDB,
		"verdict":  verdict,
	})
}

func (s *Server) handleAdmin(w http.ResponseWriter, r *http.Request) {
	key := r.URL.Query().Get("key")
	if subtle.ConstantTimeCompare([]byte(key), []byte(s.cfg.AdminKey)) != 1 || s.cfg.AdminKey == "" {
		writeError(w, 403, "forbidden")
		return
	}

	s.mu.Lock()
	type spkInfo struct {
		SpeakerID string  `json:"speaker_id"`
		Name      string  `json:"name"`
		Gender    string  `json:"gender"`
		AgeRange  string  `json:"age_range"`
		Dialect   string  `json:"dialect"`
		CreatedAt string  `json:"created_at"`
		Done      int     `json:"done"`
		Skipped   int     `json:"skipped"`
		Minutes   float64 `json:"minutes"`
	}
	var list []spkInfo
	totalMins := 0.0
	for _, st := range s.speakers {
		list = append(list, spkInfo{
			SpeakerID: st.ID,
			Name:      fmt.Sprintf("%v", st.Profile["name"]),
			Gender:    fmt.Sprintf("%v", st.Profile["gender"]),
			AgeRange:  fmt.Sprintf("%v", st.Profile["age_range"]),
			Dialect:   fmt.Sprintf("%v", st.Profile["dialect"]),
			CreatedAt: fmt.Sprintf("%v", st.Profile["created_at"]),
			Done:      len(st.Recorded),
			Skipped:   len(st.Skipped),
			Minutes:   st.Minutes,
		})
		totalMins += st.Minutes
	}
	s.mu.Unlock()

	writeJSON(w, 200, map[string]interface{}{
		"speakers": list,
		"totals": map[string]interface{}{
			"speakers": len(list),
			"minutes":  totalMins,
		},
	})
}

func mustMarshal(v interface{}) []byte {
	b, _ := json.Marshal(v)
	return b
}

// Middleware & Main
func main() {
	cfg := loadConfig()
	srv := &Server{
		cfg:    cfg,
		tokens: make(map[string]string),
		rl:     NewRateLimiter(),
	}

	if err := srv.loadScript(); err != nil {
		log.Fatalf("Failed to load script: %v", err)
	}
	if err := srv.loadTokens(); err != nil {
		log.Fatalf("Failed to load tokens: %v", err)
	}
	if err := srv.loadSecrets(); err != nil {
		log.Fatalf("Failed to load secrets: %v", err)
	}
	if err := srv.rebuildState(); err != nil {
		log.Printf("Warning during rebuild: %v", err)
	}

	go srv.rl.cleanupLoop()

	mux := http.NewServeMux()
	mux.HandleFunc("/", srv.handleStatic)
	mux.HandleFunc("/api/script_info", srv.handleScriptInfo)
	mux.HandleFunc("/api/speaker", srv.handleSpeaker)
	mux.HandleFunc("/api/me", srv.handleMe)
	mux.HandleFunc("/api/sentence", srv.handleSentence)
	mux.HandleFunc("/api/audio", srv.handleAudio)
	mux.HandleFunc("/api/recordings", srv.handleRecordings)
	mux.HandleFunc("/api/upload", srv.handleUpload)
	mux.HandleFunc("/api/skip", srv.handleSkip)
	mux.HandleFunc("/api/miccheck", srv.handleMicCheck)
	mux.HandleFunc("/api/admin", srv.handleAdmin)
	mux.HandleFunc("/api/secret", srv.handleSetSecret)
	mux.HandleFunc("/api/login", srv.handleLogin)
	mux.HandleFunc("/tts/", srv.handleTTS)

	// Security headers middleware
	secured := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		w.Header().Set("Permissions-Policy", "microphone=(self)")
		w.Header().Set("X-Frame-Options", "DENY")
		mux.ServeHTTP(w, r)
	})

	// Logging middleware
	logHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		lw := &logWriter{ResponseWriter: w, status: 200}
		secured.ServeHTTP(lw, r)
		duration := time.Since(start)
		log.Printf("%s %s %d %v", r.Method, r.URL.Path, lw.status, duration)
	})

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           logHandler,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	go func() {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
		<-sig
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		server.Shutdown(ctx)
	}()

	log.Printf("Starting server on %s", cfg.Addr)
	if err := server.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatalf("HTTP server error: %v", err)
	}
	log.Println("Server stopped")
}

type logWriter struct {
	http.ResponseWriter
	status int
}

func (lw *logWriter) WriteHeader(code int) {
	lw.status = code
	lw.ResponseWriter.WriteHeader(code)
}
