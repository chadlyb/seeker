// m5relay lets the Linux eval VM use models served on the Mac.
//
// The VM may reach only the PC's 192.168.0.169:8080, where llama-server used to
// listen. m5relay listens there instead, checks the same bearer key, and forwards
// to llmster on the Mac through the SSH tunnel (PC 127.0.0.1:1234). For each
// model alias it sets the llmster model key and fills in sampling fields the
// request leaves out, the way serve.ps1 set vendor sampling on llama-server.
//
// Usage:
//
//	m5relay -listen 192.168.0.169:8080 -upstream http://127.0.0.1:1234 \
//	        -key-file C:\Users\Rewt\.config\llama\eval-vm-api-key -models models.json
package main

import (
	"bytes"
	"crypto/subtle"
	"encoding/json"
	"flag"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"time"
)

// modelConfig describes one alias the harness may ask for.
type modelConfig struct {
	// Key is the model identifier llmster expects.
	Key string `json:"key"`
	// Defaults are request fields set only when the request lacks them.
	Defaults map[string]any `json:"defaults"`
}

func main() {
	listen := flag.String("listen", "192.168.0.169:8080", "address to listen on")
	upstream := flag.String("upstream", "http://127.0.0.1:1234", "llmster base URL (the SSH tunnel)")
	keyFile := flag.String("key-file", "", "file holding the bearer key clients must send")
	modelsFile := flag.String("models", "models.json", "JSON object mapping model aliases to configs")
	flag.Parse()

	keyBytes, err := os.ReadFile(*keyFile)
	if err != nil {
		log.Fatalf("read key: %v", err)
	}
	key := strings.TrimSpace(string(keyBytes))
	if key == "" {
		log.Fatal("key file is empty")
	}

	models := map[string]modelConfig{}
	data, err := os.ReadFile(*modelsFile)
	if err != nil {
		log.Fatalf("read models: %v", err)
	}
	if err := json.Unmarshal(data, &models); err != nil {
		log.Fatalf("parse models: %v", err)
	}

	target, err := url.Parse(*upstream)
	if err != nil {
		log.Fatalf("parse upstream: %v", err)
	}
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.FlushInterval = -1 // stream tokens as they arrive
	// Send the upstream's own Host, as keepAlive does. dsserve rejects any other
	// Host to guard against DNS rebinding.
	director := proxy.Director
	proxy.Director = func(r *http.Request) {
		director(r)
		r.Host = target.Host
	}

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		if subtle.ConstantTimeCompare([]byte(got), []byte(key)) != 1 {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		// llmster has no key of its own; don't pass ours along.
		r.Header.Del("Authorization")
		stream := true
		if r.Method == http.MethodPost && r.Body != nil {
			var err error
			if stream, err = rewriteBody(r, models); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
		}
		log.Printf("%s %s %s stream=%v", r.RemoteAddr, r.Method, r.URL.Path, stream)
		if !stream && strings.HasSuffix(r.URL.Path, "/chat/completions") {
			keepAlive(w, r, target)
			return
		}
		proxy.ServeHTTP(w, r)
	})

	log.Printf("listening on %s, forwarding to %s, %d model aliases", *listen, *upstream, len(models))
	// No read or write timeouts: a long reply can take many minutes.
	log.Fatal(http.ListenAndServe(*listen, handler))
}

// keepAlive serves a non-streaming chat completion without letting the client's
// read timeout expire. LiteLLM's HTTP client gives up after 600 s with no bytes,
// and on the Mac a 16K-token reply can take longer than that. So once a reply
// has taken 30 s, it sends a 200 status, then a space every 30 s until the reply
// arrives, then the reply. JSON allows leading whitespace, so the client parses
// the reply unchanged.
//
// A reply that arrives within the first 30 s keeps its real status and headers.
// That matters for errors: llmster rejects an over-long prompt at once with a
// 400, and clients recognize that as a context overflow (Terminus-2 then
// summarizes). Only an error that arrives after the 200 is committed reaches the
// client with status 200 and the error JSON as body.
func keepAlive(w http.ResponseWriter, r *http.Request, target *url.URL) {
	out := r.Clone(r.Context())
	out.URL.Scheme, out.URL.Host = target.Scheme, target.Host
	out.Host = target.Host
	out.RequestURI = ""

	type result struct {
		status int
		header http.Header
		body   []byte
		err    error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := http.DefaultClient.Do(out)
		if err != nil {
			done <- result{err: err}
			return
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			log.Printf("upstream status %d: %.200s", resp.StatusCode, b)
		} else {
			logUsage(b)
		}
		done <- result{resp.StatusCode, resp.Header, b, err}
	}()

	flusher, _ := w.(http.Flusher)
	committed := false // whether the 200 status has gone out
	tick := time.NewTicker(30 * time.Second)
	defer tick.Stop()
	for {
		select {
		case res := <-done:
			if res.err != nil {
				log.Printf("upstream error: %v", res.err)
				msg, _ := json.Marshal(map[string]any{"error": map[string]any{"message": "m5relay: " + res.err.Error()}})
				if !committed {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadGateway)
				}
				w.Write(msg)
				return
			}
			if !committed {
				for k, vs := range res.header {
					if k == "Content-Length" {
						continue
					}
					for _, v := range vs {
						w.Header().Add(k, v)
					}
				}
				w.WriteHeader(res.status)
			}
			w.Write(res.body)
			return
		case <-tick.C:
			if !committed {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				committed = true
			}
			w.Write([]byte(" "))
			if flusher != nil {
				flusher.Flush()
			}
		case <-r.Context().Done():
			log.Printf("client went away: %v", r.Context().Err())
			return
		}
	}
}

// logUsage records a reply's token counts. The SWE context watch reads these lines.
func logUsage(body []byte) {
	var r struct {
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if json.Unmarshal(body, &r) == nil && r.Usage.Prompt > 0 {
		log.Printf("usage prompt=%d completion=%d total=%d", r.Usage.Prompt, r.Usage.Completion, r.Usage.Prompt+r.Usage.Completion)
	}
}

// rewriteBody maps the model alias to its llmster key and fills in defaults.
// It reports whether the request asks for a streamed reply. Bodies that aren't
// JSON objects, or name an unknown model, pass through unchanged.
func rewriteBody(r *http.Request, models map[string]modelConfig) (stream bool, err error) {
	raw, err := io.ReadAll(r.Body)
	r.Body.Close()
	if err != nil {
		return false, err
	}
	var body map[string]any
	if json.Unmarshal(raw, &body) == nil {
		stream, _ = body["stream"].(bool)
		name, _ := body["model"].(string)
		name = strings.TrimPrefix(name, "openai/")
		if cfg, ok := models[name]; ok {
			body["model"] = cfg.Key
			for k, v := range cfg.Defaults {
				if _, set := body[k]; !set {
					body[k] = v
				}
			}
			if raw, err = json.Marshal(body); err != nil {
				return false, err
			}
		}
	}
	r.Body = io.NopCloser(bytes.NewReader(raw))
	r.ContentLength = int64(len(raw))
	r.Header.Del("Content-Length")
	return stream, nil
}
