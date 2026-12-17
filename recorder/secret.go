package main

// Resume by name + secret word: a volunteer who lost their private link can type
// the name they registered with and a short secret word they chose.
//
// Only an HMAC of (name, word) under a random server key ("pepper", stored in
// REC_DATA/pepper) is kept, in REC_DATA/secrets.json: key -> speaker id. Both
// parts are case- and space-insensitive so phone keyboards do not get in the way.
// Words are meant to be easy, so guessing is held back by per-name and per-IP limits.

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"
)

func normWords(s string) string {
	return strings.ToLower(strings.Join(strings.Fields(stripControl(s)), " "))
}

func (s *Server) secretKey(name, word string) string {
	m := hmac.New(sha256.New, s.pepper)
	m.Write([]byte(normWords(name) + "\x00" + normWords(word)))
	return hex.EncodeToString(m.Sum(nil))
}

func (s *Server) loadSecrets() error {
	pp := filepath.Join(s.cfg.DataDir, "pepper")
	if b, err := os.ReadFile(pp); err == nil {
		if s.pepper, err = hex.DecodeString(strings.TrimSpace(string(b))); err != nil || len(s.pepper) < 32 {
			return fmt.Errorf("bad pepper file %s", pp)
		}
	} else if os.IsNotExist(err) {
		s.pepper = make([]byte, 32)
		if _, err := rand.Read(s.pepper); err != nil {
			return err
		}
		if err := os.MkdirAll(s.cfg.DataDir, 0o750); err != nil {
			return err
		}
		if err := os.WriteFile(pp, []byte(hex.EncodeToString(s.pepper)+"\n"), 0o600); err != nil {
			return err
		}
	} else {
		return err
	}
	s.secrets = map[string]string{}
	b, err := os.ReadFile(filepath.Join(s.cfg.DataDir, "secrets.json"))
	if os.IsNotExist(err) {
		return nil
	} else if err != nil {
		return err
	}
	return json.Unmarshal(b, &s.secrets)
}

// hasSecret: caller holds s.mu.
func (s *Server) hasSecret(sid string) bool {
	for _, v := range s.secrets {
		if v == sid {
			return true
		}
	}
	return false
}

func readBody(w http.ResponseWriter, r *http.Request, v interface{}) bool {
	if r.Method != http.MethodPost {
		writeError(w, 405, "POST only")
		return false
	}
	r.Body = http.MaxBytesReader(w, r.Body, 4096)
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		writeError(w, 400, "bad request")
		return false
	}
	return true
}

// POST api/secret {token, secret}: set (or replace) the speaker's secret word.
func (s *Server) handleSetSecret(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Token  string `json:"token"`
		Secret string `json:"secret"`
	}
	if !readBody(w, r, &body) {
		return
	}
	if !s.rl.Allow("secret:"+body.Token, 20, time.Hour) {
		writeError(w, 429, "rate limit exceeded")
		return
	}
	word := normWords(body.Secret)
	if n := utf8.RuneCountInString(word); n < 4 || n > 64 {
		writeError(w, 400, "secret_length")
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sid, ok := s.tokens[body.Token]
	st := s.speakers[sid]
	if !ok || st == nil {
		writeError(w, 403, "invalid token")
		return
	}
	name := fmt.Sprint(st.Profile["name"])
	key := s.secretKey(name, word)
	if other, taken := s.secrets[key]; taken && other != sid {
		writeError(w, 409, "secret_taken")
		return
	}
	for k, v := range s.secrets {
		if v == sid {
			delete(s.secrets, k)
		}
	}
	s.secrets[key] = sid
	if err := atomicWrite(filepath.Join(s.cfg.DataDir, "secrets.json"), mustMarshal(s.secrets)); err != nil {
		writeError(w, 500, "save failed")
		return
	}
	writeJSON(w, 200, map[string]interface{}{"ok": true, "name": name})
}

// POST api/login {name, secret} -> {token, name}
func (s *Server) handleLogin(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name   string `json:"name"`
		Secret string `json:"secret"`
	}
	if !readBody(w, r, &body) {
		return
	}
	name := normWords(body.Name)
	if name == "" || normWords(body.Secret) == "" {
		writeError(w, 400, "name and secret required")
		return
	}
	if !s.rl.Allow("login-ip:"+getClientIP(r), envInt("REC_LOGINS_PER_IP_HOUR", 60), time.Hour) ||
		!s.rl.Allow("login-name:"+name, 10, time.Hour) {
		writeError(w, 429, "rate limit exceeded")
		return
	}
	key := s.secretKey(name, body.Secret)
	s.mu.Lock()
	defer s.mu.Unlock()
	sid, ok := s.secrets[key]
	if !ok {
		writeError(w, 404, "not_found")
		return
	}
	for tok, v := range s.tokens {
		if v == sid {
			pname := name
			if st := s.speakers[sid]; st != nil {
				pname = fmt.Sprint(st.Profile["name"])
			}
			writeJSON(w, 200, map[string]interface{}{"token": tok, "name": pname})
			return
		}
	}
	writeError(w, 404, "not_found")
}
