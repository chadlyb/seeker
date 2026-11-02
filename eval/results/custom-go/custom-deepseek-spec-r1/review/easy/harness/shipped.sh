export PATH=$PATH:/usr/local/go/bin
go version
sha256sum /src/logtally
cp -r /src/. /app/; cd /app; go build -o /tmp/fresh ./cmd/logtally; sha256sum /tmp/fresh
go build -o /app/rebuilt ./cmd/logtally; sha256sum /app/rebuilt; rm /app/rebuilt
go build ./cmd/logtally; sha256sum /app/logtally
timeout 10 /src/logtally /app/data/sample; echo "shipped binary rc=$?"
