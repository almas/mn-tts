package main

// Serves the in-browser TTS (web/mntts/dist) under /tts/: the engine, the WASM runtime and the model.
// Blogs live on *.blogmn.net subdomains and load it from www.blogmn.net/voice/tts/, so it answers CORS
// for those origins. Files are versioned by directory (v1/, v2/ ...), hence immutable caching.

import (
	"net/http"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
)

var ttsOrigin = regexp.MustCompile(`^https://([a-z0-9-]+\.)*blogmn\.net$`)

var ttsTypes = map[string]string{
	".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
	".json": "application/json; charset=utf-8", ".wasm": "application/wasm",
	".onnx": "application/octet-stream", ".html": "text/html; charset=utf-8",
}

func (s *Server) handleTTS(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead && r.Method != http.MethodOptions {
		writeError(w, 405, "method not allowed")
		return
	}
	h := w.Header()
	if o := r.Header.Get("Origin"); ttsOrigin.MatchString(o) || (o != "" && os.Getenv("REC_TTS_DEV_ORIGIN") == o) {
		h.Set("Access-Control-Allow-Origin", o)
	}
	h.Add("Vary", "Origin")
	h.Add("Vary", "Accept-Encoding")
	h.Set("Cross-Origin-Resource-Policy", "cross-origin")
	if r.Method == http.MethodOptions {
		h.Set("Access-Control-Allow-Methods", "GET, HEAD")
		h.Set("Access-Control-Max-Age", "86400")
		w.WriteHeader(204)
		return
	}
	rel := path.Clean("/" + strings.TrimPrefix(r.URL.Path, "/tts/"))
	file := filepath.Join(s.cfg.TTSDir, filepath.FromSlash(rel))
	st, err := os.Stat(file)
	if err != nil || st.IsDir() || strings.HasSuffix(rel, ".gz") {
		writeError(w, 404, "not found")
		return
	}
	ext := filepath.Ext(rel)
	if t, ok := ttsTypes[ext]; ok {
		h.Set("Content-Type", t)
	}
	if ext == ".html" {
		h.Set("Cache-Control", "no-cache")
	} else {
		h.Set("Cache-Control", "public, max-age=31536000, immutable")
	}
	// precompressed copy (build.mjs writes .gz for the text files and the WASM runtime)
	if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
		if gz, err := os.Stat(file + ".gz"); err == nil && !gz.IsDir() {
			h.Set("Content-Encoding", "gzip")
			file = file + ".gz"
		}
	}
	f, err := os.Open(file)
	if err != nil {
		writeError(w, 404, "not found")
		return
	}
	defer f.Close()
	fi, _ := f.Stat()
	http.ServeContent(w, r, "", fi.ModTime(), f)
}
