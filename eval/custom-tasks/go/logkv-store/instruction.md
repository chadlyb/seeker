# logkv: an append-only key/value store with crash recovery

Implement a persistent key/value store backed by a single append-only log file.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `logkv`, Go 1.25).
  Standard library only; do not change the module path.
- Put your code in package `logkv` in the module root.
- Any `_test.go` files you write are removed before verification. The verifier's
  tests import `logkv`, inspect the log file byte by byte, construct damaged log
  files by hand, and run concurrent operations under `go test -race`.

## API (exactly)

```go
package logkv

var (
	ErrEmptyKey    = errors.New("logkv: empty key")
	ErrKeyTooLarge = errors.New("logkv: key too large")
	ErrCorrupt     = errors.New("logkv: corrupt log")
	ErrClosed      = errors.New("logkv: store closed")
)

type Store struct { /* ... */ }

// Open opens (creating it if necessary, mode 0644) the log file at path and
// rebuilds the in-memory state from it. See "Recovery".
func Open(path string) (*Store, error)

// Put stores value under key (appending one put record).
func (s *Store) Put(key, value []byte) error

// Get returns a copy of the value stored under key.
func (s *Store) Get(key []byte) ([]byte, bool)

// Delete removes key (appending one delete record). Deleting a key that is
// not present writes nothing and returns nil.
func (s *Store) Delete(key []byte) error

// Len returns the number of live keys.
func (s *Store) Len() int

// Keys returns all live keys in ascending (byte-wise) order; never nil.
func (s *Store) Keys() []string

// Compact rewrites the log so that it contains exactly one put record per live
// key, in ascending key order.
func (s *Store) Compact() error

// Close closes the store. Further calls: Put/Delete/Compact return ErrClosed,
// Get returns (nil, false). Close on a closed store returns nil.
func (s *Store) Close() error
```

All methods must be safe for concurrent use from multiple goroutines.

## Record format

The log is a sequence of records with no header or padding:

```
+----------------+----------------------------------------------+----------------+
| length L       | body (L bytes)                               | CRC            |
| uint32 BE      | op (1 byte) | keylen K (uint16 BE) | key (K) | value (L-3-K)  | uint32 BE      |
+----------------+----------------------------------------------+----------------+
```

- `op` is `0x01` for put and `0x02` for delete. A delete record has no value
  bytes (`L == 3 + K`).
- `K` is 1..65535. `Put`/`Delete` with an empty key return `ErrEmptyKey`; with a
  key longer than 65535 bytes `ErrKeyTooLarge`. Neither writes anything.
- CRC is `hash/crc32.ChecksumIEEE` over the body bytes only.
- A `nil` value and an empty value are the same: a put record with no value
  bytes, and `Get` returns an empty (non-nil or nil) slice with `true`.
- `Put`/`Delete` each append exactly one record, so after
  `Put("a","hello")`, `Put("bc",nil)`, `Delete("a")` the file is exactly the
  concatenation of those three records. `Put` and `Get` must copy: later changes
  to the caller's slices (or to the slice returned by `Get`) must not affect the
  store.

## Recovery (in `Open`)

Read records from the start of the file:

1. If fewer than 4 bytes remain, or the header's `L` is larger than the number
   of bytes remaining after the header minus 4 (i.e. the record is incomplete),
   the remainder is a **torn tail**: discard it, truncate the file to the end of
   the last good record, and succeed.
2. Otherwise compute the CRC of the body. If it does not match and this record
   ends exactly at the end of the file, it is also a torn tail (same handling).
   If it does not match and more bytes follow, return an error wrapping
   `ErrCorrupt` and leave the file unmodified.
3. If the CRC matches but the body is structurally invalid (`L < 3`, `op` not 1
   or 2, `K == 0`, `3 + K > L`, or a delete record with value bytes), return an
   error wrapping `ErrCorrupt` (wherever the record is) and leave the file
   unmodified.
4. Otherwise apply the record (put sets the key, delete removes it) and continue.

After recovery new records are appended after the last good record, so a store
that was truncated during `Open` and then written to has a valid log again.

## Compaction

`Compact` writes the canonical log (one put record per live key, ascending key
order, same encoding as above) to `path + ".tmp"`, syncs it, and atomically
replaces the log with `os.Rename(tmp, path)`. Afterwards the store keeps working
on the new file (appends go to its end), the `.tmp` file no longer exists, and
the file content is exactly the canonical encoding. Compacting an empty store
produces an empty file.

## Other behaviour

- `Open` on a path whose directory does not exist returns an error (from the
  OS).
- Reopening a store after `Close` yields the same keys and values.
- Values may be large (the tests use values of about 1 MiB).
