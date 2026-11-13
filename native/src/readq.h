// The read queue: expert records read in chunks by a pool of worker threads, demand reads before
// guesses. Each read belongs to an id (the engine uses the cache slot it fills); an id has at most
// one read at a time. Within a level, reads go in the order they were started, and a read's
// chunks go out in order, several workers taking consecutive chunks at once, so records land one
// after another instead of all near the end. See ../TODO.md ("Demand reads before guesses") for
// the measurements behind it (dsn_pread).
//
// A mirror is a copy of the expert files on a second drive. With one, each read is split: its
// first bytes come from the first drive and the rest from the mirror, each drive with its own
// workers, so one record reads from both at once (TODO.md, "A second drive").

#ifndef DSN_READQ_H
#define DSN_READQ_H

#include <stdint.h>

typedef struct dsn_readq dsn_readq;

enum { READQ_DEMAND, READQ_GUESS };

// ids 0 .. n_ids - 1; worker threads for the first drive and for the mirror (0: no mirror); chunk
// bytes per pread; fifo puts every read at one level, and makes promote and cancel do nothing (to
// compare against)
dsn_readq *dsn_readq_open(int n_ids, int workers, int mirror_workers, uint64_t chunk, int fifo);
// Drops queued chunks and waits for those in flight.
void dsn_readq_close(dsn_readq *q);

// Starts reading len bytes at off into dst, for id, which must have no read in flight: bytes
// [0, split) from fd and [split, len) from mirror_fd, the same file on the mirror. mirror_fd < 0
// reads it all from fd.
void dsn_readq_start(dsn_readq *q, int id, int fd, int mirror_fd, uint64_t off, uint64_t len, uint64_t split,
                     void *dst, int level);
// Whether id has a read queued or in flight, without waiting.
int dsn_readq_busy(dsn_readq *q, int id);
// Moves id's queued chunks to the demand level, behind the demand reads already there.
void dsn_readq_promote(dsn_readq *q, int id);
// Drops id's queued chunks; chunks in flight finish. Returns 1 if any were dropped, so id's
// buffer won't be whole, or 0 if the read will complete.
int dsn_readq_cancel(dsn_readq *q, int id);
// Whether any read has failed.
int dsn_readq_failed(dsn_readq *q);
// Since open: bytes read from both drives, of them from the mirror (may be NULL), and seconds
// with at least one chunk in flight (the drives busy).
void dsn_readq_counters(dsn_readq *q, uint64_t *bytes, uint64_t *mirror_bytes, double *busy_s);

#endif
