"""Redis backend: `RedisMailboxClient`, a client of a mailbox kept on a Redis server. Layout
and the reasoning per operation: ``ideas/04-mailbox.md`` section 6.

Keys (prefix ``el:``; ``{batch}`` is the batch's 16 raw id bytes). Everything belongs to a
batch: there is no key per task.

- ``b:{batch}``      hash: ``n``, ``nf`` (frames), ``fmt``, ``after_b`` (the dependencies'
                     raw batch ids, 16 bytes each), ``submitted_at`` (set when the batch
                     exists), ``finished_at``, ``error`` (why tasks failed without
                     running), ``amax`` (how many attempt bitmaps there are)
- ``b:{batch}:f{i}`` the batch's TaskUpdate frame ``i`` (2: uids, 3: meta, 4: deep, 5: deep
                     offsets), as put; readers slice one row out with ``GETRANGE``
- ``b:{batch}:s:{state}`` one bitmap per state: bit r set = row r is in that state (a row
                     is in exactly one). Counts are their ``BITCOUNT``s
- ``b:{batch}:a{k}`` bitmap: bit r set = row r was sent at least k times
- ``b:{batch}:r:f``  the result rows (`encode_result_row` payloads), appended as they come
- ``b:{batch}:r:o``  end offsets into ``r:f``, int64 LE, one per stored result
- ``b:{batch}:r:r``  the row of each stored result, int32 LE, in the order stored
- ``b:{batch}:w``    the batch's doorbell (list), rung once every task is terminal
- ``q``              work queue (stream, group ``bridges``): an entry is ``batch`` and
                     ``rows`` ("" = all of them, else a bitmap of them)
- ``idx``            batch ids by submit time (sorted set); ``held`` batches waiting on deps
                     (set); ``rdeps_b:{batch}`` batches waiting on a batch (set)
- ``bridge:{consumer}`` a bridge's heartbeat (string with expiry)

**A task's state changes in one place, the `_MOVE` script**: creating a batch (a move from
``new``), taking, releasing, completing (which also stores the results), cancelling, and
settling the batches that wait on a batch. It works on ``(batch, rows)``, the rows as a
bitmap: a move is a few ``BITOP``s over the batch, with no loop over rows. The legal moves
are `schema.TRANSITIONS`; what entering or leaving each state also does (queue entries,
held set, dependents, doorbells, expiry) is written once, there. Python only builds the
calls (`_add_move`) and sends them (`_run`).
"""

import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import (
    STATE_CODE,
    TERMINAL,
    TRANSITIONS,
    BatchInfo,
    BatchResults,
    Claim,
    ResultChunk,
    TaskState,
    info_dict,
)

_PREFIX = "el:"
_GROUP = "bridges"
_WAIT_CHUNK_S = 2.0
# Rows per `complete` move: storing a result costs a little Lua work (no Redis call of its
# own), and a bounded call never holds the server for long.
_ROWS_PER_SCRIPT = 10000
_UID = 16
_FRAME_UIDS, _FRAME_META, _FRAME_DEEP, _FRAME_DEEP_OFF = 2, 3, 4, 5


def _lua_set(states) -> str:
    return "{" + ", ".join(f"{s.value}=true" for s in sorted(states, key=lambda s: s.value)) + "}"


# --------------------------------------------------------------------------------------- #
#  The Lua scripts                                                                        #
# --------------------------------------------------------------------------------------- #
#
# Redis runs a Lua script atomically: no other command runs while a script runs, so a
# script sees and leaves the data consistent with no locks. Every state change happens in
# `_MOVE` for this reason. The scripts are sent once (SCRIPT LOAD) and called by their SHA
# (EVALSHA, see `_run`); KEYS is not used, every argument comes in ARGV.
#
# Lua for readers who know another language:
#   - `local x = 1` declares a variable (without `local` it is a global). `--` starts a
#     comment. `..` joins strings: 'b:' .. id. `~=` is "not equal". `nil` is None.
#   - The only container is the *table*, used as both list and dict. As a list it is
#     indexed **from 1**: `t[1]` is the first item, `#t` its length,
#     `table.insert(t, x)` appends, `table.remove(t)` pops the last one, `ipairs(t)`
#     iterates (index, value) in order, `pairs(t)` iterates (key, value) in any order.
#     As a dict: `t[k] = v`, `t.name` is `t['name']`, a missing key reads as nil.
#   - `ARGV` is the list of string arguments of the call (from 1). `tonumber(s)` parses a
#     number (nil if it can't); `redis.call('CMD', ...)` runs a Redis command and returns
#     its reply (a missing key is `false`, so `x or ''` gives a default).
#   - Strings are byte strings and also 1-based: `string.byte(s, i)` is the i-th byte as a
#     number, `string.sub(s, i, j)` the bytes i..j (inclusive), `string.char(a, b, ...)`
#     builds a string from byte values, `string.rep(s, n)` repeats s n times.
#   - `unpack(t, i, j)` spreads list items i..j as separate arguments. `math.floor` rounds
#     down (Lua numbers are floats: integer division is math.floor(a / b)).
#   - `function(i) return x end` is a lambda; functions can return several values:
#     `local a, b = f()`.
#
# Row numbers are 0-based everywhere (as in Python and in the TaskUpdate frames); the
# 1-based arithmetic only appears where Lua indexes a list or a string.


# The start of every script. P is the key prefix ('el:') and GROUP the bridges' consumer
# group on the work-queue stream, both filled in from Python when the module loads.
_LUA_COMMON = (
    """
-- P: prefix of every key. GROUP: the consumer group of the bridges on the work queue.
local P, GROUP = '"""
    + _PREFIX
    + """', '"""
    + _GROUP
    + """'

-- bkey(b): the key of batch b's hash, 'el:b:<batch id>'. Batch ids reach the scripts raw
-- (16 bytes, like task uids; Python converts from and to the 32-hex form users see). The
-- batch's other keys are this plus a suffix: ':s' (states), ':a' (attempts), ':w'
-- (doorbell), ':f<i>' (frame i), ':r:f' / ':r:o' / ':r:r' (results, their end offsets,
-- their rows).
local function bkey(b) return P .. 'b:' .. b end
"""
)

# _MOVE: move rows of one batch from one state to another, and do everything that entering
# or leaving a state implies. One call does one of four things, chosen by its arguments:
#
#   create  (ARGV 10 = '1')        a put: the batch's frames and hash are written already;
#                                  give every row its first state (queued, held or failed)
#   take    (ARGV 2 = 'submitted') a bridge took the batch's work-queue entry: move the
#                                  rows to submitted (or failed / lost) and return the frames
#   complete (ARGV 2 = '')         each row to done or failed, and the rows that finish get
#                                  their result rows appended
#   one target (anything else)     release (-> queued), cancel (-> cancelled)
#
# States are bitmaps, one per state: bit r of 'b:<batch>:s:<state>' is set when row r is in
# that state (a row is in exactly one). A set of rows is a bitmap too (a "mask"), so a move
# is a few BITOPs over the whole batch, done in C: no Lua loop over rows.
#
# ARGV (all strings):
#   1 batch id, raw (16 bytes)
#   2 to: the target state for every row; '' = complete
#   3 rows: a bitmap of the rows (bit r = row r), starting at byte ARGV 4; '' = every row
#   4 the byte offset of ARGV 3 (Python sends only the bytes the rows span)
#   5 acks: comma list of work-queue entry ids to acknowledge. For a take, the taken entry:
#     acked here only if no row was sent (otherwise the bridge acks it when its rows finish)
#   6 ttl: seconds a finished batch's keys are kept
#   7 now: the time, stored as submitted_at / finished_at
#   8 max_attempts (take): a row already sent this many times becomes 'lost'
#   9 fmt (take): the bridge's task format; a batch put in another format is failed
#   10 create: '1' to create the batch
#   11 error: why rows moved to 'failed' without running; kept as the batch's 'error'
#   12.. complete only: 12 the failed rows' bitmap ('' = none), 13 its byte offset, 14 the
#     rows in the order of the results, int32 little endian, 15 their result rows,
#     concatenated, 16 their offsets into 15, int64 little endian, one more than rows
#
# Answer: {number of rows moved, the moved rows ('' if all n, else their bitmap from byte
# 0), n, then for a take that sent rows: the number of frames, then the frames if they
# are small (1 MB in all)}. Create answers {1}.
#
# Keys are built inside the script from the prefix (not passed in KEYS): fine on one Redis
# server, but not Redis Cluster safe.
_MOVE = (
    _LUA_COMMON
    + """
-- The state tables below are generated from mailbox/schema.py when the module loads, so
-- Python and Lua can never disagree on states or legal moves.

-- STATES: every state a stored row can be in ('new' is no bit set: only before create).
local STATES = {"""
    + ", ".join(f"'{s.value}'" for s in TaskState if s != TaskState.NEW)
    + """}
-- TERMINAL[state] is true for the states a task never leaves: done, failed, cancelled, lost.
local TERMINAL = """
    + _lua_set(TERMINAL)
    + """
-- ALLOWED[from][to] is true when a task may move from state `from` to state `to`
-- (schema.TRANSITIONS). A row whose move isn't allowed is skipped, not an error: e.g.
-- completing a task that was cancelled meanwhile does nothing.
local ALLOWED = {"""
    + ", ".join(f"{f.value}={_lua_set(t)}" for f, t in TRANSITIONS.items())
    + """}

-- A take returns the batch's frames in its answer only up to this many bytes in all.
local INLINE_FRAMES = 1048576

-- The arguments, named (see the comment above _MOVE in Python for each).
local batch, to, rows_arg, rows_off = ARGV[1], ARGV[2], ARGV[3], tonumber(ARGV[4])
local acks, ttl, now = ARGV[5], tonumber(ARGV[6]), ARGV[7]
local max_attempts, fmt = tonumber(ARGV[8]), ARGV[9]
local create, common_err = ARGV[10] == '1', ARGV[11]
-- Batches that wait (--after) on a batch whose outcome became known during this call.
-- after_change adds them; the end of the script settles each one (queue it, fail it, or
-- keep it held).
local work = {}
-- Temporary keys made by this call (tmp): deleted before it returns.
local temps = {}

-- split('a,b,c') -> {'a', 'b', 'c'}: a comma-separated string as a list of strings.
-- An empty string gives an empty list. (string.gmatch loops over every run of non-commas.)
local function split(s)
  local out = {}
  for x in string.gmatch(s, '[^,]+') do table.insert(out, x) end
  return out
end

-- tohex(u): raw bytes as hex text, e.g. the bytes 0x0a 0xff -> '0aff'. Only for error
-- messages: users know a batch by its id, the 16 raw bytes in hex. (gsub replaces every
-- byte '.' by its two hex digits.)
local function tohex(u)
  return (u:gsub('.', function(c) return string.format('%02x', string.byte(c)) end))
end

-- Bitmaps. Redis strings used as arrays of bits: row r is bit r, counted from the most
-- significant bit of byte 0 (as SETBIT / GETBIT number them). Missing bytes, or a missing
-- key, read as zeros. BITOP AND / OR / XOR dest a b ... combine whole bitmaps into dest,
-- and BITCOUNT counts the set bits, both in C. They take keys only, never Lua strings, so
-- a set of rows that arrives as an argument, and the results in between, are stored in
-- temporary keys first.
--   skey(b, s)  the bitmap of the rows of batch b in state s
--   akey(b, k)  the rows of batch b sent at least k times (attempts, see add_attempt)
--   tmp(b, n)   a temporary key, deleted at the end of the call
local function skey(b, s) return bkey(b) .. ':s:' .. s end
local function akey(b, k) return bkey(b) .. ':a' .. k end
local function tmp(b, name)
  local k = bkey(b) .. ':t:' .. name
  temps[k] = true
  return k
end
local function count(k) return redis.call('BITCOUNT', k) end

-- all_mask(n): the bitmap of every row of a batch of n: n one bits, then zeros to the end
-- of the last byte (so no bit past the last row is ever set).
local function all_mask(n)
  local s = string.rep('\\255', math.floor(n / 8))
  if n % 8 > 0 then s = s .. string.char(256 - 2 ^ (8 - n % 8)) end
  return s
end

-- load_mask(b, name, mask, off): a set of rows given as an argument (bitmap bytes starting
-- at byte `off`), stored in a temporary key. SETRANGE pads the bytes before `off` with
-- zeros. An empty mask gives an empty set.
local function load_mask(b, name, mask, off)
  local k = tmp(b, name)
  redis.call('DEL', k)
  if mask ~= '' then redis.call('SETRANGE', k, off, mask) end
  return k
end

-- check_dependencies(b): may batch b run yet? Its dependencies are batches, in the field
-- 'after_b' of its hash as raw 16-byte ids back to back (empty: none). A batch is judged by
-- its state bitmaps: met when all its n tasks are 'done', failed as soon as one is failed /
-- cancelled / lost (it can then never be all done). Returns one of:
--   'failed', reason        a dependency is unknown / expired, or did not succeed
--   'held', nil, pending_b  some have not finished: pending_b = those batches' raw ids
--   'queued'                every dependency succeeded (or there are none)
local function check_dependencies(b)
  local pending_b = {}
  local after_b = redis.call('HGET', bkey(b), 'after_b') or ''
  -- i = 1, 17, 33, ...: the first byte of each 16-byte batch id (Lua strings are 1-based)
  for i = 1, #after_b, 16 do
    local d = string.sub(after_b, i, i + 15)
    local h = redis.call('HMGET', bkey(d), 'n', 'submitted_at')
    if not h[1] or not h[2] then
      return 'failed', 'dependency ' .. tohex(d) .. ' is gone'
    end
    if count(skey(d, 'failed')) + count(skey(d, 'cancelled')) + count(skey(d, 'lost')) > 0 then
      return 'failed', 'dependency ' .. tohex(d) .. ' did not succeed'
    end
    if count(skey(d, 'done')) < tonumber(h[1]) then table.insert(pending_b, d) end
  end
  if #pending_b > 0 then return 'held', nil, pending_b end
  return 'queued'
end

-- batch_keys(b): every key that belongs to batch b -- its hash, doorbell, result keys,
-- state bitmaps, attempt bitmaps ('amax' of them) and its nf frame keys. Used to give them
-- all an expiry once every task of the batch has finished.
local function batch_keys(b)
  local bk = bkey(b)
  local keys = {bk, bk .. ':w', bk .. ':r:f', bk .. ':r:o', bk .. ':r:r'}
  for _, s in ipairs(STATES) do table.insert(keys, skey(b, s)) end
  local h = redis.call('HMGET', bk, 'nf', 'amax')
  for k = 1, tonumber(h[2] or '0') do table.insert(keys, akey(b, k)) end
  for i = 0, tonumber(h[1] or '0') - 1 do table.insert(keys, bk .. ':f' .. i) end
  return keys
end

-- after_change(b, t): rows of batch b just moved to state t. Only a terminal t matters:
--   1. A row moved to 'failed' without a result (common_err set): the reason is kept once,
--      as the batch's 'error'.
--   2. Batches that wait on this batch ('rdeps_b:<batch>') are collected into `work` when
--      its outcome is now known: a row ended other than 'done' (the dependents fail), or
--      every row has finished. The set is then deleted.
--   3. If every row of the batch is now terminal: note finished_at, ring the batch
--      doorbell ':w' and give all the batch's keys an expiry.
local function after_change(b, t)
  if not TERMINAL[t] then return end
  local bk = bkey(b)
  if t == 'failed' and common_err ~= '' then redis.call('HSETNX', bk, 'error', common_err) end
  local n = tonumber(redis.call('HGET', bk, 'n'))
  local fin = count(skey(b, 'done')) + count(skey(b, 'failed'))
            + count(skey(b, 'cancelled')) + count(skey(b, 'lost'))
  if t ~= 'done' or fin == n then
    local rd = P .. 'rdeps_b:' .. b
    for _, d in ipairs(redis.call('SMEMBERS', rd)) do table.insert(work, d) end
    redis.call('DEL', rd)
  end
  if fin == n then
    redis.call('HSET', bk, 'finished_at', now)
    redis.call('LPUSH', bk .. ':w', '1')
    for _, k in ipairs(batch_keys(b)) do redis.call('EXPIRE', k, ttl) end
  end
end

-- move(b, M, t, name): THE state change. Every other piece of code that changes a task's
-- state goes through here.
--   b     the batch id
--   M     the key of the rows to move (a bitmap); nil = every row of the batch
--   t     the target state
--   name  if given, the moved rows are left in the temporary key tmp(b, name)
-- For every state f that may move to t (ALLOWED[f][t]), the rows to move are
-- part = S_f AND M -- the rows of M that are in f (temporary key 'part_<f>'). That AND is the guard: a row in a state
-- that can't move to t is in no such part and stays. Then S_f XOR part clears them from f
-- (part is inside S_f) and S_t OR part sets them in t. Without M, part is all of S_f:
-- S_t OR S_f, then S_f is deleted. A move to the same state (submitted -> submitted at a
-- reclaim) counts as moved but changes nothing.
-- Returns the moved rows' key (or nil) and how many moved.
local function move(b, M, t, name)
  local tk = skey(b, t)
  local moved = name and tmp(b, name)
  if moved then redis.call('DEL', moved) end
  -- First every from-state's part and its count, then the changes: a part counted after
  -- S_t had changed would count rows twice (queued -> submitted, then submitted ->
  -- submitted would see them again).
  local parts, nmoved, changed = {}, 0, 0
  for _, f in ipairs(STATES) do
    if ALLOWED[f] and ALLOWED[f][t] then
      local src = skey(b, f)
      if M then
        src = tmp(b, 'part_' .. f)
        redis.call('BITOP', 'AND', src, skey(b, f), M)
      end
      local c = count(src)
      if c > 0 then
        nmoved = nmoved + c
        if moved then redis.call('BITOP', 'OR', moved, moved, src) end
        if f ~= t then table.insert(parts, {f, src, c}) end
      end
    end
  end
  for _, x in ipairs(parts) do
    local f, src, c = x[1], x[2], x[3]
    local fk = skey(b, f)
    redis.call('BITOP', 'OR', tk, tk, src)
    if M then redis.call('BITOP', 'XOR', fk, fk, src) else redis.call('DEL', fk) end
    changed = changed + c
  end
  if changed > 0 then after_change(b, t) end
  return moved, nmoved
end

-- add_attempt(b, moved, upto): the rows in `moved` were sent once more. Attempts are a
-- thermometer: bit r of akey(b, k) is set when row r was sent at least k times, so "sent
-- max_attempts times already" is the bitmap akey(b, max_attempts) itself. One more attempt
-- sets the next bit up: akey(k) |= akey(k - 1) AND moved, from the top down (so each step
-- reads akey(k - 1) before it changes), and akey(1) |= moved. The moved rows are below
-- max_attempts (the take made the others lost), so `upto` = max_attempts is high enough.
-- 'amax' in the batch hash is the highest one ever written, for readers.
local function add_attempt(b, moved, upto)
  local carry = tmp(b, 'carry')
  for k = upto, 2, -1 do
    redis.call('BITOP', 'AND', carry, akey(b, k - 1), moved)
    redis.call('BITOP', 'OR', akey(b, k), akey(b, k), carry)
  end
  redis.call('BITOP', 'OR', akey(b, 1), akey(b, 1), moved)
  if upto > tonumber(redis.call('HGET', bkey(b), 'amax') or '0') then
    redis.call('HSET', bkey(b), 'amax', upto)
  end
end

-- store_results(b, nfinished, md, mf, rows_bin, payload, offs): append the result rows of
-- the rows that just finished to the batch's result columns. Row rows[i] (int32 i of
-- rows_bin) has result bytes offs[i] .. offs[i + 1] - 1 of payload (offs: int64 little
-- endian, one more than rows). md / mf: the keys of the rows that just moved to done /
-- failed, nfinished how many. The offsets are stored shifted by what ':r:f' already holds,
-- so they stay offsets into it.
--   Usually every row finished here, and everything is appended as it came.
--   Otherwise (a duplicate, a row cancelled or finished earlier) only the rows whose bit
--   is set in md OR mf are kept, each once: the one loop over rows in this script, at most
--   _ROWS_PER_SCRIPT long and only in that case.
local function store_results(b, nfinished, md, mf, rows_bin, payload, offs)
  if nfinished == 0 then return end
  local bk = bkey(b)
  local nrows = #rows_bin / 4
  local base = redis.call('STRLEN', bk .. ':r:f')
  local off = function(i) return (struct.unpack('<i8', offs, 8 * (i - 1) + 1)) end
  local ends, acc = {}, 0
  if nfinished == nrows then
    for i = 1, nrows do table.insert(ends, struct.pack('<i8', base + off(i + 1))) end
    redis.call('APPEND', bk .. ':r:f', payload)
    redis.call('APPEND', bk .. ':r:o', table.concat(ends))
    redis.call('APPEND', bk .. ':r:r', rows_bin)
    return
  end
  local fin = tmp(b, 'finished')
  redis.call('BITOP', 'OR', fin, md, mf)
  local fs = redis.call('GET', fin) or ''
  local pieces, rws, seen = {}, {}, {}
  for i = 1, nrows do
    local r = (struct.unpack('<i4', rows_bin, 4 * (i - 1) + 1))
    local byte = string.byte(fs, math.floor(r / 8) + 1) or 0
    if not seen[r] and bit.band(byte, bit.rshift(128, r % 8)) ~= 0 then
      seen[r] = true
      local s, e = off(i), off(i + 1)
      table.insert(pieces, string.sub(payload, s + 1, e))
      acc = acc + (e - s)
      table.insert(ends, struct.pack('<i8', base + acc))
      table.insert(rws, struct.pack('<i4', r))
    end
  end
  redis.call('APPEND', bk .. ':r:f', table.concat(pieces))
  redis.call('APPEND', bk .. ':r:o', table.concat(ends))
  redis.call('APPEND', bk .. ':r:r', table.concat(rws))
end

-- enqueue(b, moved, c, n): add an entry to the work queue (the stream 'el:q', id chosen by
-- Redis with '*') so a bridge takes the c rows of batch b in the bitmap `moved`. The
-- entry's 'rows' field is '' when it is the whole batch, else that bitmap.
local function enqueue(b, moved, c, n)
  local rows = ''
  if c < n then rows = redis.call('GET', moved) end
  redis.call('XADD', P .. 'q', '*', 'batch', b, 'rows', rows)
end

-- settle(b): batch b is held (waiting on dependencies) and one of them just settled.
-- Check again: if a dependency is still running, keep it held; otherwise take it off the
-- held set and move all its rows to queued (and add a work-queue entry for them), or to
-- failed (with the reason as the batch's error) if a dependency did not succeed. Failing it
-- settles the batches waiting on it, which after_change adds to `work` in turn.
local function settle(b)
  if redis.call('SISMEMBER', P .. 'held', b) == 0 then return end
  local verdict, why = check_dependencies(b)
  if verdict == 'held' then return end
  redis.call('SREM', P .. 'held', b)
  if verdict == 'queued' then
    local moved, c = move(b, nil, 'queued', 'moved')
    if c > 0 then enqueue(b, moved, c, tonumber(redis.call('HGET', bkey(b), 'n'))) end
  else
    common_err = why
    move(b, nil, 'failed')
  end
end

-- ack(entries): the work-queue entries are done with. XACK removes each from its bridge's
-- pending list (so it is never taken over by another bridge), XDEL removes it from the
-- stream itself (so the stream does not grow forever).
local function ack(entries)
  for _, e in ipairs(entries) do
    redis.call('XACK', P .. 'q', GROUP, e)
    redis.call('XDEL', P .. 'q', e)
  end
end

-- ---------------------------------------------------------------- the script's work ---
local bk = bkey(batch)
local out

-- CREATE (a put). Python has already written the batch's frames and its hash ('n' rows,
-- 'after_b', ...). Here the batch gets 'submitted_at', which marks it as existing (Python
-- refused the put if the batch existed), and its first state: check_dependencies decides
-- it, and that state's bitmap is set to every row.
--   queued: one work-queue entry for all its rows;
--   held:   in the 'held' set, and registered with every unfinished dependency's
--           'rdeps_b:<batch>', so that its finishing settles it;
--   failed: a dependency did not succeed; after_change writes the error, rings the
--           doorbell and settles dependents, as for any failure.
-- The batch is also added to 'idx' (batch ids by time, for `el ls`).
if create then
  local n = tonumber(redis.call('HGET', bk, 'n'))
  local verdict, why, pending_b = check_dependencies(batch)
  redis.call('ZADD', P .. 'idx', now, batch)
  redis.call('HSET', bk, 'submitted_at', now)
  redis.call('SET', skey(batch, verdict), all_mask(n))
  if verdict == 'failed' then
    common_err = why
    after_change(batch, 'failed')
  elseif verdict == 'held' then
    redis.call('SADD', P .. 'held', batch)
    for _, d in ipairs(pending_b) do redis.call('SADD', P .. 'rdeps_b:' .. d, batch) end
  else
    redis.call('XADD', P .. 'q', '*', 'batch', batch, 'rows', '')
  end
  out = {1}
else
  local n = tonumber(redis.call('HGET', bk, 'n') or '0')
  -- M: the rows to move (nil = every row)
  local M = nil
  if rows_arg ~= '' then M = load_mask(batch, 'rows', rows_arg, rows_off) end
  if n == 0 then
    -- the batch is unknown or expired: nothing to move
    ack(split(acks))
    out = {0, '', 0}
  elseif to == 'submitted' then
    -- TAKE. A bridge took this batch's work-queue entry (the rows it lists) and will send
    -- them to the node right after:
    --   the batch was put in another task format than the bridge reads (fmt): its rows
    --     move to failed;
    --   rows already sent max_attempts times (in akey(max_attempts)) move to lost;
    --   the others move to submitted, and get one more attempt.
    -- A row that is no longer queued (e.g. cancelled since the entry was added) is
    -- simply not moved. Answer: if no row is to be sent, the entry is acked here and
    -- {0, '', n} returned. Otherwise {count, rows, n, nf, frames...}: the bridge sends the
    -- frames (selecting the rows if not all of them went) and acks the entry once those
    -- finish. The frames come in the answer only if they total INLINE_FRAMES bytes or
    -- less; bigger ones the bridge reads with plain GETs after this call, since copying
    -- hundreds of MB through Lua holds Redis (about 0.2 s per 170 MB). They never change
    -- while rows of the batch are out.
    local put_fmt = redis.call('HGET', bk, 'fmt') or ''
    local moved, sent = nil, 0
    if put_fmt ~= fmt then
      common_err = 'task format mismatch: ' .. put_fmt .. ' != ' .. fmt
      move(batch, M, 'failed')
    else
      local upto = math.max(max_attempts, 1)
      local spent = akey(batch, upto)
      if max_attempts < 1 or count(spent) > 0 then
        -- some rows may be out of attempts: L = the rows of M among them
        if M == nil then M = load_mask(batch, 'rows', all_mask(n), 0) end
        local L = tmp(batch, 'lost')
        if max_attempts < 1 then
          redis.call('BITOP', 'OR', L, M)
        else
          redis.call('BITOP', 'AND', L, M, spent)
        end
        if count(L) > 0 then
          move(batch, L, 'lost')
          redis.call('BITOP', 'XOR', M, M, L)
        end
      end
      moved, sent = move(batch, M, 'submitted', 'moved')
      if sent > 0 then add_attempt(batch, moved, upto) end
    end
    if sent == 0 then
      ack(split(acks))
      out = {0, '', n}
    else
      local nf = tonumber(redis.call('HGET', bk, 'nf'))
      out = {sent, sent == n and '' or redis.call('GET', moved), n, nf}
      -- small frames come back here (one round trip); big ones the bridge reads itself
      local size = 0
      for i = 0, nf - 1 do size = size + redis.call('STRLEN', bk .. ':f' .. i) end
      if size <= INLINE_FRAMES then
        for i = 0, nf - 1 do table.insert(out, redis.call('GET', bk .. ':f' .. i)) end
      end
    end
  elseif to == '' then
    -- COMPLETE. M: the rows with a result; F: those that failed (inside M), so the done
    -- ones are M XOR F. The rows that finish get their result rows appended; the entries
    -- in `acks` (nothing of them left out) are acknowledged.
    local F = load_mask(batch, 'failed_rows', ARGV[12], tonumber(ARGV[13]))
    local D = tmp(batch, 'done_rows')
    redis.call('BITOP', 'XOR', D, M, F)
    local md, cd = move(batch, D, 'done', 'moved_done')
    local mf, cf = move(batch, F, 'failed', 'moved_failed')
    store_results(batch, cd + cf, md, mf, ARGV[14], ARGV[15], ARGV[16])
    ack(split(acks))
    out = {cd + cf, '', n}
  else
    -- EVERY OTHER MOVE: every row to `to`. Release (back to queued, when a send failed or
    -- the node was lost) puts the rows that moved back on the work queue as a new entry;
    -- cancel only moves them. The entries in `acks` are then acknowledged.
    local moved, c = move(batch, M, to, 'moved')
    if to == 'queued' and c > 0 then enqueue(batch, moved, c, n) end  -- release
    ack(split(acks))
    out = {c, '', n}
  end
end

-- Settle the batches waiting on batches settled in this call. settle() can fail more
-- batches, which push their own dependents onto `work`, so loop until it is empty. All of
-- it happens inside this one atomic call.
while #work > 0 do settle(table.remove(work)) end
-- The temporary keys go before anyone can see them.
for k in pairs(temps) do redis.call('DEL', k) end
return out
"""
)

_SCRIPTS = {"move": _MOVE}


def _to_str(v) -> Optional[str]:
    return None if v is None else (v.decode() if isinstance(v, bytes) else str(v))


def _uid(id: str) -> Optional[bytes]:
    """A task or batch id (32 hex) as its raw 16 bytes; None if it isn't one."""
    try:
        u = bytes.fromhex(id)
    except (ValueError, TypeError):
        return None
    return u if len(u) == _UID else None


def _braw(batch: str) -> bytes:
    """A batch id (32 hex, as the API has it) as stored in Redis: its raw 16 bytes. Text
    that isn't a batch id is kept as is, so a key built from it exists nowhere (a reader
    then finds nothing) and never matches a real batch's key, whose id part is 16 bytes."""
    return _uid(batch) or batch.encode()


def _bhex(raw) -> str:
    """A batch id read from Redis (16 raw bytes) as the API has it: 32 hex."""
    return bytes(raw).hex()


# The states a stored row can be in (one bitmap each); NEW is no bit set.
_STATES = [s for s in TaskState if s != TaskState.NEW]


def _row_mask(rows) -> Tuple[bytes, int]:
    """Rows as the script takes them: a bitmap (bit r = row r, most significant bit first,
    as Redis numbers bits) covering only the bytes the rows span, and the byte it starts
    at. Never empty: an empty bitmap means every row."""
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    if len(rows) == 0:
        raise ValueError("no rows")
    lo = int(rows[0]) // 8
    bits = np.zeros((int(rows[-1]) // 8 - lo + 1) * 8, dtype=np.uint8)
    bits[rows - lo * 8] = 1
    return np.packbits(bits).tobytes(), lo


def _mask_rows(mask: bytes, n: int) -> np.ndarray:
    """The rows of a bitmap from byte 0 (a take's answer, a queue entry)."""
    return np.flatnonzero(np.unpackbits(np.frombuffer(mask, dtype=np.uint8))[:n])


class RedisMailboxClient(MailboxClient):
    """A `MailboxClient` for a mailbox kept on one Redis server (or one Redis database).
    Thread-safe like redis-py's client (a connection pool)."""

    def __init__(self, url: str, result_ttl: float = 7 * 86400, **redis_kwargs):
        try:
            import redis
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "The redis mailbox needs redis-py: pip install 'ensemble_launcher[mailbox]'"
            ) from e
        self._redis_mod = redis
        self.url = url
        self.result_ttl = int(result_ttl)
        self.r = redis.Redis.from_url(url, **redis_kwargs)
        self._q = self._key("q")
        self._idx = self._key("idx")
        self._load_scripts()
        try:
            # id 0: entries put before the group existed are handed out too.
            self.r.xgroup_create(self._q, _GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def _load_scripts(self) -> None:
        self._sha = {name: self.r.script_load(src) for name, src in _SCRIPTS.items()}

    # ------------------------------------------------------------------ keys

    @staticmethod
    def _key(*parts: str) -> str:
        return _PREFIX + ":".join(parts)

    @staticmethod
    def _batch_key(batch: str, suffix: str = "") -> bytes:
        """The key of batch ``batch`` (its 32-hex id) plus ``suffix``: ``el:b:<16 raw
        bytes><suffix>``."""
        return _PREFIX.encode() + b"b:" + _braw(batch) + suffix.encode()

    # ------------------------------------------------------------------ moves

    def _add_move(self, p, batch: str, to: Optional[TaskState], rows="*", *, acks=(),
                  max_attempts: int = 0, fmt: str = "", create: bool = False, error: str = "",
                  results: Optional[ResultChunk] = None) -> None:  # fmt: skip
        """Queue one `_MOVE` on pipeline ``p``: ``rows`` of ``batch`` to ``to``, or with
        ``results`` (a complete) each of its rows to done / failed, storing the result rows;
        ``acks``: work-queue entries to ack. ``rows``: ``"*"`` (all), row numbers (never
        empty), or a queue entry's bitmap (bytes). The batch goes to the script raw."""
        extra = ()
        if results is not None:
            rows = np.asarray(results.rows, dtype=np.int64)
            failed = rows[np.frombuffer(results.states, dtype=np.uint8)
                          == STATE_CODE[TaskState.FAILED]]  # fmt: skip
            fmask, foff = _row_mask(failed) if len(failed) else (b"", 0)
            extra = (fmask, foff, rows.astype("<i4").tobytes(), results.payload,
                     np.ascontiguousarray(results.offsets, dtype="<i8").tobytes())  # fmt: skip
        if isinstance(rows, str):
            mask, off = b"", 0  # "*"
        elif isinstance(rows, bytes):
            mask, off = rows, 0
        else:
            mask, off = _row_mask(rows)
        p.evalsha(self._sha["move"], 0, _braw(batch), to.value if to is not None else "", mask,
                  off, ",".join(acks), self.result_ttl, time.time(), max_attempts, fmt,
                  int(create), error, *extra)  # fmt: skip

    def _run(self, build: Callable) -> list:
        """``build(p)`` on a pipeline, executed: one round trip. Plain ``EVALSHA`` (a redis-py
        ``Script`` in a pipeline sends ``SCRIPT EXISTS`` first, a second round trip). If the
        server lost the scripts (restart, ``SCRIPT FLUSH``), no script in the pipeline ran
        (the other commands are idempotent): load them and run the pipeline again."""
        for attempt in range(2):
            with self.r.pipeline(transaction=False) as p:
                build(p)
                try:
                    return p.execute()
                except self._redis_mod.exceptions.NoScriptError:
                    if attempt:
                        raise
                    self._load_scripts()
        return []  # unreachable

    @staticmethod
    def _moved_rows(res) -> Optional[np.ndarray]:
        """The moved rows of a take's answer: None for all (``''``), else from its bitmap."""
        mask, n = bytes(res[1] or b""), int(res[2])
        return None if not mask else _mask_rows(mask, n)

    # ------------------------------------------------------------------ producers

    def put(self, frames, batch, after=()) -> str:
        from ensemble_launcher.comm.messages import TaskUpdate
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        frames = [bytes(f) for f in frames]
        n = TaskUpdate.from_byte_array(frames).ntasks
        if n == 0:
            raise ValueError("a batch needs at least one task")
        if _uid(batch) is None:
            raise ValueError(f"a batch id is 32 hex characters (new_batch_id), not {batch!r}")
        after = list(after)
        # Dependencies are batches already in the mailbox, checked before anything is
        # written; stored raw, 16 bytes each, in 'after_b'.
        if after:
            bad = [d for d in after if _uid(d) is None]
            if bad:
                raise KeyError(f"unknown dependency {bad[0]}")
            with self.r.pipeline(transaction=False) as p:
                for d in after:
                    p.hexists(self._batch_key(d), "submitted_at")
                found = p.execute()
            for d, ok in zip(after, found):
                if not ok:
                    raise KeyError(f"unknown dependency {d}")
        bk = self._batch_key(batch)
        if self.r.exists(bk):
            raise ValueError(f"batch {batch} already exists")

        def build(p):
            for i, f in enumerate(frames):
                p.set(self._batch_key(batch, f":f{i}"), f)
            p.hset(bk, mapping={"n": n, "nf": len(frames), "fmt": TASK_FORMAT,
                                "after_b": b"".join(_uid(d) for d in after)})  # fmt: skip
            self._add_move(p, batch, TaskState.QUEUED, create=True)

        self._run(build)
        return batch

    def cancel(self, batch: str, rows=None) -> Optional[int]:
        n = self._size(batch)
        if n is None:
            return None
        if rows is not None:
            rows = np.asarray(list(rows), dtype=np.int64)
            rows = rows[(rows >= 0) & (rows < n)]
            if len(rows) == 0:
                return 0
        else:
            rows = "*"
        (res,) = self._run(
            lambda p: self._add_move(p, batch, TaskState.CANCELLED, rows, error="cancelled")
        )
        return int(res[0])

    # ------------------------------------------------------------------ readers

    def _head(self, batch: str, p=None):
        """``HMGET n submitted_at amax error`` of the batch, on pipeline ``p`` if given."""
        fields = ("n", "submitted_at", "amax", "error")
        if p is not None:
            return p.hmget(self._batch_key(batch), fields)
        return self.r.hmget(self._batch_key(batch), fields)

    @staticmethod
    def _exists(head) -> bool:
        """Whether a batch exists, from its `_head`: put and created (``submitted_at``)."""
        return head[0] is not None and head[1] is not None

    def _size(self, batch: str) -> Optional[int]:
        """The batch's task count (None: unknown, expired, or a put not finished yet)."""
        head = self._head(batch)
        return int(head[0]) if self._exists(head) else None

    def _states_of(self, batch: str, rows: np.ndarray, amax: int):
        """The state codes (`STATE_CODE`) and attempts of ``rows`` (in range), as two uint8
        arrays aligned with them: one pipeline of ``GETRANGE``s over the bytes the rows span,
        of every state bitmap and attempt bitmap."""
        codes = np.full(len(rows), STATE_CODE[TaskState.NEW], dtype=np.uint8)
        tries = np.zeros(len(rows), dtype=np.uint8)
        if len(rows) == 0:
            return codes, tries
        lo, hi = int(rows.min()) // 8, int(rows.max()) // 8
        keys = [self._batch_key(batch, f":s:{s.value}") for s in _STATES]
        keys += [self._batch_key(batch, f":a{k}") for k in range(1, amax + 1)]
        with self.r.pipeline(transaction=False) as p:
            for k in keys:
                p.getrange(k, lo, hi)
            vals = p.execute()
        idx = rows - lo * 8
        width = (hi - lo + 1) * 8

        def bits(v):
            b = np.zeros(width, dtype=bool)
            got = np.unpackbits(np.frombuffer(v or b"", dtype=np.uint8)).astype(bool)
            b[: len(got)] = got[:width]
            return b[idx]

        for s, v in zip(_STATES, vals[: len(_STATES)]):
            codes[bits(v)] = STATE_CODE[s]
        for v in vals[len(_STATES) :]:
            tries += bits(v)
        return codes, tries

    @staticmethod
    def _rows_in(rows, n: int) -> np.ndarray:
        rows = np.arange(n) if rows is None else np.asarray(rows, dtype=np.int64)
        return rows[(rows >= 0) & (rows < n)]

    def status(self, batch: str) -> Optional[BatchInfo]:
        with self.r.pipeline(transaction=False) as p:
            p.hmget(self._batch_key(batch), "n", "submitted_at", "finished_at", "error")
            p.hget(self._batch_key(batch), "after_b")  # raw ids: read on its own
            for s in _STATES:
                p.bitcount(self._batch_key(batch, f":s:{s.value}"))
            (n, sub, fin, err), after_b, *counts = p.execute()
        if n is None or sub is None:
            return None
        after_b = after_b or b""
        return BatchInfo(
            id=batch,
            n=int(n),
            counts={s: int(c) for s, c in zip(_STATES, counts)},
            submitted_at=float(sub),
            finished_at=float(fin) if fin else None,
            after=[after_b[i : i + _UID].hex() for i in range(0, len(after_b), _UID)],
            error=_to_str(err) or None,
        )

    def row_states(self, batch: str, rows=None):
        head = self._head(batch)
        if not self._exists(head):
            return None
        rows = self._rows_in(rows, int(head[0]))
        codes, tries = self._states_of(batch, rows, int(head[2] or 0))
        return rows, codes, tries

    def results(self, batch: str, rows=None) -> Optional[BatchResults]:
        bk = self._batch_key(batch)
        whole = rows is None
        with self.r.pipeline(transaction=False) as p:
            self._head(batch, p)
            p.get(bk + b":r:r")
            p.get(bk + b":r:o")
            if whole:
                p.get(bk + b":r:f")
            res = p.execute()
        head, stored_rows, ends = res[:3]
        if not self._exists(head):
            return None
        n = int(head[0])
        rows = self._rows_in(rows, n)
        codes, tries = self._states_of(batch, rows, int(head[2] or 0))
        # where row r's result is: its position in the stored order (-1: none). Every stored
        # row is there once: a row's result is stored only when it first finishes.
        stored_rows = np.frombuffer(stored_rows or b"", dtype="<i4")
        ends = np.frombuffer(ends or b"", dtype="<i8")
        k = min(len(stored_rows), len(ends))  # equal, unless read during an append
        where = np.full(n, -1, dtype=np.int64)
        where[stored_rows[:k]] = np.arange(k)
        offsets = np.concatenate([np.zeros(1, dtype=np.int64), ends[:k]])
        pos = where[rows]
        if whole:
            payload = res[3] or b""
        else:
            # only the rows asked: one GETRANGE each, repacked as a column of their own
            have = np.flatnonzero(pos >= 0)
            with self.r.pipeline(transaction=False) as p:
                for i in have:
                    j = int(pos[i])
                    p.getrange(bk + b":r:f", int(offsets[j]), int(offsets[j + 1]) - 1)
                pieces = p.execute() if len(have) else []
            payload = b"".join(pieces)
            offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
            np.cumsum([len(x) for x in pieces], out=offsets[1:])
            pos = np.full(len(rows), -1, dtype=np.int64)
            pos[have] = np.arange(len(have))
        return BatchResults(batch=batch, rows=rows, states=codes, attempts=tries, pos=pos,
                            payload=payload, offsets=offsets,
                            error=_to_str(head[3]) or None)  # fmt: skip

    def _wait_for_doorbell(self, bell, deadline: Optional[float]) -> bool:
        """Block until doorbell ``bell`` has rung or ``deadline`` passes; whether it rang.
        The caller first checks that the batch exists: an unknown one's bell never rings.
        ``BLMOVE bell bell`` is a move from the list to itself: it blocks while the list is
        empty (or the key missing) and, once rung, rotates the token in place, so the token,
        the key and its expiry stay and every waiter sees it; a bell already rung returns at
        once. In bounded chunks: the client's socket timeout would cut an endless block, and
        a ring still wakes us at once."""
        while True:
            block = _WAIT_CHUNK_S
            if deadline is not None:
                block = min(block, deadline - time.monotonic())
                if block <= 0:
                    return False
            if self.r.blmove(bell, bell, block, "RIGHT", "LEFT") is not None:
                return True

    def wait(self, batch: str, timeout: Optional[float] = None) -> Optional[BatchInfo]:
        deadline = None if timeout is None else time.monotonic() + timeout
        # One round trip: does the batch exist, and has its bell rung (LMOVE: the
        # non-blocking rotate)? Only an unfinished batch is waited on.
        bell = self._batch_key(batch, ":w")
        with self.r.pipeline(transaction=False) as p:
            p.hexists(self._batch_key(batch), "submitted_at")
            p.lmove(bell, bell, "RIGHT", "LEFT")
            exists, rung = p.execute()
        if not exists:
            return None
        if rung is None:
            self._wait_for_doorbell(bell, deadline)
        return self.status(batch)

    def list(self, limit: int = 100) -> List[BatchInfo]:
        out: List[BatchInfo] = []
        start, page = 0, 50
        while len(out) < limit:
            raw = self.r.zrevrange(self._idx, start, start + page - 1)
            if not raw:
                break
            start += page
            gone = []
            for b in raw:
                info = self.status(_bhex(b))
                if info is None:
                    gone.append(b)
                elif len(out) < limit:
                    out.append(info)
            if gone:
                self.r.zrem(self._idx, *gone)  # expired batches
                start -= len(gone)
        return out

    def task_info(self, batch: str, rows) -> List[Dict]:
        from ensemble_launcher.ensemble.ensemble import (
            META_DTYPE,
            decode_meta_array,
            meta_row_values,
        )

        size = META_DTYPE.itemsize
        rows = [int(r) for r in rows]
        with self.r.pipeline(transaction=False) as p:
            for r in rows:
                p.getrange(
                    self._batch_key(batch, f":f{_FRAME_META}"), r * size, r * size + size - 1
                )
            metas = p.execute()
        return [info_dict(meta_row_values(decode_meta_array(m), 0)) if m else {} for m in metas]

    def task(self, batch: str, row: int):
        from ensemble_launcher.ensemble.ensemble import META_DTYPE, decode_task

        n = self._size(batch)
        if n is None or not 0 <= row < n:
            return None
        size = META_DTYPE.itemsize
        with self.r.pipeline(transaction=False) as p:
            p.getrange(
                self._batch_key(batch, f":f{_FRAME_UIDS}"), row * _UID, row * _UID + _UID - 1
            )
            p.getrange(
                self._batch_key(batch, f":f{_FRAME_META}"), row * size, row * size + size - 1
            )
            p.getrange(self._batch_key(batch, f":f{_FRAME_DEEP_OFF}"), row * 8, row * 8 + 15)
            uid, meta, off = p.execute()
        start, end = np.frombuffer(off, dtype=np.int64)
        deep = self.r.getrange(self._batch_key(batch, f":f{_FRAME_DEEP}"), int(start), int(end) - 1)
        return decode_task(uid, meta, deep)

    # ------------------------------------------------------------------ the bridge

    def _take_entries(
        self, entries: List[Tuple[str, str, bytes]], max_attempts: int
    ) -> List[Claim]:
        """Claims for ``(entry, batch, rows)`` this consumer now owns: the take move per
        entry. An entry with nothing left to send is acked by the move and gives no claim."""
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        res = self._run(lambda p: [
            self._add_move(p, batch, TaskState.SUBMITTED, rows or "*", acks=[entry],
                           max_attempts=max_attempts, fmt=TASK_FORMAT)
            for entry, batch, rows in entries
        ])  # fmt: skip
        sent = [(e, r) for e, r in zip(entries, res) if int(r[0]) > 0]
        if not sent:
            return []
        # Big frames don't come in the answer: read with plain GETs, which don't hold Redis
        # while it writes them out.
        big = [(batch, int(r[3])) for (_, batch, _), r in sent if len(r) == 4]
        fetched = []
        if big:
            with self.r.pipeline(transaction=False) as p:
                for batch, nf in big:
                    for i in range(nf):
                        p.get(self._batch_key(batch, f":f{i}"))
                fetched = p.execute()
        claims, at = [], 0
        for (entry, batch, _), r in sent:
            nf = int(r[3])
            if len(r) == 4:
                frames, at = fetched[at : at + nf], at + nf
            else:
                frames = list(r[4:])
            claims.append(Claim(entry=entry, batch=batch, frames=frames,
                                rows=self._moved_rows(r), n=int(r[2])))  # fmt: skip
        return claims

    @staticmethod
    def _entries(items) -> List[Tuple[str, str, bytes]]:
        """``(entry, batch, rows)`` of stream items. An item without fields is an entry
        deleted from the stream, which Redis < 7 still hands to XCLAIM: skipped."""
        return [(_to_str(entry), _bhex(fields[b"batch"]), bytes(fields[b"rows"]))
                for entry, fields in items if fields]  # fmt: skip

    def take(self, consumer: str, block_s: float, max_attempts: int) -> Optional[Claim]:
        # block_s <= 0: don't block. A BLOCK that times out returns only on Redis's timer tick
        # (``hz``, 10/s by default), so even "BLOCK 1" can take 100 ms.
        deadline = time.monotonic() + max(block_s, 0.0)
        while True:
            left = deadline - time.monotonic()
            block = max(1, int(left * 1000)) if left > 0 else None
            resp = self.r.xreadgroup(_GROUP, consumer, {self._q: ">"}, count=1, block=block)
            items = [it for _stream, its in resp or [] for it in its]
            if not items:
                return None
            claims = self._take_entries(self._entries(items), max_attempts)
            if claims:
                return claims[0]
            # nothing to send in that entry (cancelled, finished): try the next one

    def complete(self, results: Sequence[ResultChunk]) -> None:
        # One move per _ROWS_PER_SCRIPT rows, so no call holds the server for long. A batch's
        # acks go with its last move: an entry is acked only once all its rows are stored.
        by_batch: Dict[str, List[ResultChunk]] = defaultdict(list)
        for c in results:
            by_batch[c.batch].append(c)
        moves = []
        for chunks in by_batch.values():
            c = ResultChunk.concat(chunks)
            n = len(c.rows)
            for lo in range(0, n, _ROWS_PER_SCRIPT):
                hi = min(lo + _ROWS_PER_SCRIPT, n)
                moves.append(c.select(lo, hi, c.acks if hi == n else []))
        self._run(lambda p: [
            self._add_move(p, c.batch, None, acks=c.acks, results=c) for c in moves
        ])  # fmt: skip

    def release(self, items) -> None:
        by_batch: Dict[str, Tuple[List[str], List[int]]] = defaultdict(lambda: ([], []))
        for entry, batch, rows in items:
            entries, rs = by_batch[batch]
            entries.append(entry)
            rs.extend(int(r) for r in rows)
        self._run(lambda p: [
            self._add_move(p, b, TaskState.QUEUED, rs, acks=entries)
            for b, (entries, rs) in by_batch.items() if rs
        ])  # fmt: skip

    def heartbeat(self, consumer: str, ttl_s: float) -> bool:
        old = self.r.set(self._key("bridge", consumer), 1, px=max(1, int(ttl_s * 1000)), get=True)
        return old is not None

    def reclaim(self, consumer: str, max_attempts: int) -> List[Claim]:
        consumers = [_to_str(c["name"]) for c in self.r.xinfo_consumers(self._q, _GROUP)]
        others = [c for c in consumers if c != consumer]
        with self.r.pipeline(transaction=False) as p:
            for c in others:
                p.exists(self._key("bridge", c))
            alive = p.execute()
        entries: List[Tuple[str, str, bytes]] = []
        for c, is_alive in zip(others, alive):
            if is_alive:
                continue
            while True:
                pending = self.r.xpending_range(self._q, _GROUP, min="-", max="+", count=1000,
                                                consumername=c)  # fmt: skip
                if not pending:
                    break
                got = self.r.xclaim(self._q, _GROUP, consumer, min_idle_time=0,
                                    message_ids=[x["message_id"] for x in pending])  # fmt: skip
                new = self._entries(got)
                entries.extend(new)
                # Pending ids that came back without an entry were deleted from the stream:
                # nothing to run. Redis 7+ drops them from the pending list itself; Redis 6.2
                # keeps them there, so ack them or this loop would never end.
                live = {e for e, _, _ in new}
                for x in pending:
                    if _to_str(x["message_id"]) not in live:
                        self.r.xack(self._q, _GROUP, x["message_id"])
            self.r.xgroup_delconsumer(self._q, _GROUP, c)
        return self._take_entries(entries, max_attempts)

    def close(self) -> None:
        self.r.close()

    # ------------------------------------------------------------------ for tests / tools

    def queue_length(self) -> int:
        return self.r.xlen(self._q)

    def pending_of(self, consumer: str) -> int:
        info: Dict = {_to_str(c["name"]): c for c in self.r.xinfo_consumers(self._q, _GROUP)}
        return int(info[consumer]["pending"]) if consumer in info else 0
