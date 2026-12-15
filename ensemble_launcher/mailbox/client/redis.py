"""Redis backend: `RedisMailboxClient`, a client of a mailbox kept on a Redis server. Layout
and the reasoning per operation: ``ideas/04-mailbox.md`` section 6.

Keys (prefix ``el:``; ``{uid}`` is the task's 16 raw uid bytes, so Lua builds the key from
the batch's uids frame without hex-encoding it):

- ``b:{batch}``      hash: ``n``, ``nf`` (frames), ``fmt``, ``after`` (the task
                     dependencies' raw uids, 16 bytes each), ``after_b`` (the batch
                     dependencies' raw ids, 16 bytes each), ``submitted_at``, and
                     per-state counts
- ``b:{batch}:f{i}`` the batch's TaskUpdate frame ``i`` (2: uids, 3: meta, 4: deep, 5: deep
                     offsets), as put; readers slice one row out with ``GETRANGE``
- ``b:{batch}:s``    the tasks' states: one byte per row (`schema.STATE_CODE`)
- ``b:{batch}:a``    the tasks' attempts: one byte per row
- ``b:{batch}:w``    the batch's doorbell (list), rung once every task is terminal
- ``t:{uid}``        hash: ``batch``, ``row``; once terminal ``success``, ``result``,
                     ``error``, ``finished_at``
- ``w:{uid}``        the task's doorbell
- ``q``              work queue (stream, group ``bridges``): an entry is ``batch`` and
                     ``rows`` ("" = all of them, else a comma list)
- ``idx``            batch ids by submit time (sorted set); ``held`` batches waiting on deps
                     (set); ``rdeps:{uid}`` batches waiting on a task (set);
                     ``rdeps_b:{batch}`` batches waiting on a batch (set)
- ``bridge:{consumer}`` a bridge's heartbeat (string with expiry)

**A task's state changes in one place, the `_MOVE` script**: creating a batch (a move from
``new``), taking, releasing, completing, cancelling, and settling the batches that wait on a
task. It works on ``(batch, rows)`` only; callers holding task ids look up the row first
(``t:{uid}``; a task's row never changes). The legal moves are `schema.TRANSITIONS`; what
entering or leaving each state also does (queue entries, held set, dependents, doorbells,
expiry, batch counts) is written once, there. Python only builds the calls (`_add_move`)
and sends them (`_run`).
"""

import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ensemble_launcher.mailbox.client.base import MailboxClient
from ensemble_launcher.mailbox.schema import (
    CODE_STATE,
    STATE_CODE,
    TERMINAL,
    TRANSITIONS,
    BatchInfo,
    Claim,
    MailboxRecord,
    Outcome,
    TaskState,
    info_dict,
)

_PREFIX = "el:"
_GROUP = "bridges"
_WAIT_CHUNK_S = 2.0
_INDEX_CHUNK = 10000  # rows per `_INDEX` call: no single call blocks Redis for long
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
-- (doorbell), ':f<i>' (frame i).
local function bkey(b) return P .. 'b:' .. b end
"""
)

# _MOVE: move rows of one batch from one state to another, and do everything that entering
# or leaving a state implies. One call does one of four things, chosen by its arguments:
#
#   create  (ARGV 9 = '1')        a put: the batch's frames and hash are written already;
#                                 give every row its first state (queued, held or failed)
#   take    (ARGV 2 = 'submitted') a bridge took the batch's work-queue entry: move the
#                                 rows to submitted (or failed / lost) and return the frames
#   per row (ARGV 2 = '')         complete: each row has its own target state and result
#   one target (anything else)    release (-> queued), cancel (-> cancelled), ...
#
# ARGV (all strings):
#   1 batch id, raw (16 bytes)
#   2 to: the target state for every row; '' = per row (from ARGV 11..)
#   3 rows: '*' = every row of the batch, else a comma list of row numbers ('0,5,7')
#   4 acks: comma list of work-queue entry ids to acknowledge. For a take, the taken entry:
#     acked here only if no row was sent (otherwise the bridge acks it when its rows finish)
#   5 ttl: seconds a finished task's keys are kept
#   6 now: the time, stored as finished_at
#   7 max_attempts (take): a row already sent this many times becomes 'lost'
#   8 fmt (take): the bridge's task format; a batch put in another format is failed
#   9 create: '1' to create the batch
#   10 error: the error text for rows moved to a terminal state without per-row fields
#   11.. per row, four values each, aligned with the rows list: to, success, payload, error
#
# Answer: {number of rows moved, the moved rows ('*' if all n, else a comma list), n,
# then for a take that sent rows: every frame of the batch}. Create answers {1}.
#
# Keys are built inside the script from the prefix (not passed in KEYS): fine on one Redis
# server, but not Redis Cluster safe.
_MOVE = (
    _LUA_COMMON
    + """
-- The state tables below are generated from mailbox/schema.py when the module loads, so
-- Python and Lua can never disagree on states or legal moves.

-- TERMINAL[state] is true for the states a task never leaves: done, failed, cancelled, lost.
local TERMINAL = """
    + _lua_set(TERMINAL)
    + """
-- ALLOWED[from][to] is true when a task may move from state `from` to state `to`
-- (schema.TRANSITIONS). A move that isn't allowed is skipped, not an error: e.g. completing
-- a task that was cancelled meanwhile does nothing.
local ALLOWED = {"""
    + ", ".join(f"{f.value}={_lua_set(t)}" for f, t in TRANSITIONS.items())
    + """}
-- CODE[name]: the state's number, as stored in the state array (one byte per row).
-- NAME[number]: the reverse. Both from schema.STATE_CODE.
local CODE = {"""
    + ", ".join(f"{s.value}={c}" for s, c in STATE_CODE.items())
    + """}
local NAME = {"""
    + ", ".join(f"[{c}]='{s.value}'" for s, c in STATE_CODE.items())
    + """}
-- A move of more than WHOLE rows reads and writes the per-row arrays as whole strings (one
-- GET, one SET); fewer rows use one BITFIELD command per row. Same result, different cost.
local WHOLE = 64

-- The arguments, named (see the comment above _MOVE in Python for each).
local batch, to, rows_arg, acks = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local ttl, now = tonumber(ARGV[5]), ARGV[6]
local max_attempts, fmt = tonumber(ARGV[7]), ARGV[8]
local create, common_err = ARGV[9] == '1', ARGV[10]
-- Batches that wait (--after) on a task that finished during this call. move_rows adds
-- them; the end of the script settles each one (queue it, fail it, or keep it held).
local work = {}

-- split('a,b,c') -> {'a', 'b', 'c'}: a comma-separated string as a list of strings.
-- An empty string gives an empty list. (string.gmatch loops over every run of non-commas.)
local function split(s)
  local out = {}
  for x in string.gmatch(s, '[^,]+') do table.insert(out, x) end
  return out
end

-- all_rows(n) -> {0, 1, ..., n-1}: every row number of a batch of n tasks, as a list.
-- (The list itself is 1-based, so row r is stored at index r + 1.)
local function all_rows(n)
  local rows = {}
  for r = 0, n - 1 do rows[r + 1] = r end
  return rows
end

-- parse_rows(s, n): the rows argument as a list of row numbers. '*' means every row of the
-- batch (all_rows(n)); otherwise s is a comma list, e.g. '0,5,7' -> {0, 5, 7}.
local function parse_rows(s, n)
  if s == '*' then return all_rows(n) end
  local rows = {}
  for x in string.gmatch(s, '[^,]+') do table.insert(rows, tonumber(x)) end
  return rows
end

-- tohex(u): raw bytes as hex text, e.g. the bytes 0x0a 0xff -> '0aff'. Only for error
-- messages: users know a task or a batch by its id, the 16 raw bytes in hex. (gsub replaces every byte '.' by
-- its two hex digits.)
local function tohex(u)
  return (u:gsub('.', function(c) return string.format('%02x', string.byte(c)) end))
end

-- The two per-row arrays of a batch -- states (key ':s') and attempts (key ':a') -- are
-- Redis strings used as arrays of small numbers, one byte per row: row r is byte r of the
-- string (Lua's index r + 1, strings being 1-based). Bytes past the end read as 0. These
-- four functions read and change them:
--
--   local a = open_arr(key, nrows)   open the array for a move of nrows rows
--   arr_get(a, r)                    the value of row r
--   arr_set(a, r, v)                 set row r to v (remembered, not yet written)
--   arr_flush(a)                     write every change made with arr_set
--
-- For a few rows each get / set is one BITFIELD command on the key ('u8' '#r': the r-th
-- byte), cheap for a handful of rows. For more than WHOLE rows the whole string is read
-- once by open_arr and written once by arr_flush, because one BITFIELD per row would be
-- slow for, say, 100 000 rows.

-- open_arr(key, nrows): a handle on the array at `key`, for a move of `nrows` rows. The
-- handle (a table) holds the key, whether it works on the whole string (`whole`, and then
-- the string itself in `s`), and the pending changes (`changes`: row -> new value;
-- `nchanged`: how many rows).
local function open_arr(key, nrows)
  local a = {key = key, whole = nrows > WHOLE, changes = {}, nchanged = 0}
  if a.whole then a.s = redis.call('GET', key) or '' end
  return a
end

-- arr_get(a, r): the current stored value of row r (0 if the string is shorter): byte
-- r + 1 of the string open_arr fetched, or one BITFIELD GET. Note it returns the *stored*
-- value: a change made with arr_set is not seen until flushed.
local function arr_get(a, r)
  if a.whole then return string.byte(a.s, r + 1) or 0 end
  return redis.call('BITFIELD', a.key, 'GET', 'u8', '#' .. r)[1]
end

-- arr_set(a, r, v): remember that row r becomes v. Nothing is written yet (arr_flush does
-- it). Setting the same row twice keeps the last value and counts the row once.
local function arr_set(a, r, v)
  if a.changes[r] == nil then a.nchanged = a.nchanged + 1 end
  a.changes[r] = v
end

-- arr_flush(a): write every remembered change to Redis.
--   Few rows: BITFIELD key SET u8 #<row> <value> SET ... -- one command carries many SETs,
--   cut into chunks of 1000 SETs (4000 arguments) so no argument list gets huge.
--   Whole mode: copy the string into a list of byte values (grown with zeros if a changed
--   row is past its end), put the new values in it, then turn it back into one string and
--   SET it. string.char can only take so many arguments at once, so the string is rebuilt
--   4000 bytes at a time and joined. KEEPTTL: a finished batch's expiry is not reset.
local function arr_flush(a)
  if a.nchanged == 0 then return end
  if not a.whole then
    local args = {}
    for r, v in pairs(a.changes) do
      table.insert(args, 'SET'); table.insert(args, 'u8')
      table.insert(args, '#' .. r); table.insert(args, v)
      if #args >= 4000 then redis.call('BITFIELD', a.key, unpack(args)); args = {} end
    end
    if #args > 0 then redis.call('BITFIELD', a.key, unpack(args)) end
    return
  end
  -- need: the string length the changes require (the highest changed row + 1)
  local s, need = a.s, #a.s
  for r in pairs(a.changes) do
    if r + 1 > need then need = r + 1 end
  end
  local bytes = {}
  for i = 1, need do bytes[i] = string.byte(s, i) or 0 end
  for r, v in pairs(a.changes) do bytes[r + 1] = v end
  local parts = {}
  for i = 1, need, 4000 do
    table.insert(parts, string.char(unpack(bytes, i, math.min(i + 3999, need))))
  end
  redis.call('SET', a.key, table.concat(parts), 'KEEPTTL')
end

-- uid_reader(b, nrows): returns a function uid_of(r) giving the uid of row r of batch b
-- (16 raw bytes). The uids are frame 2 of the batch's TaskUpdate, key ':f2', 16 bytes per
-- row back to back, so row r is bytes 16r .. 16r + 15. For a few rows each call is one
-- GETRANGE on that key; for more than WHOLE rows the frame is fetched once and sliced
-- locally (string.sub is 1-based and inclusive, hence the + 1 and + 16).
local function uid_reader(b, nrows)
  local fk = bkey(b) .. ':f2'
  if nrows > WHOLE then
    local col = redis.call('GET', fk) or ''
    return function(r) return string.sub(col, r * 16 + 1, r * 16 + 16) end
  end
  return function(r) return redis.call('GETRANGE', fk, r * 16, r * 16 + 15) end
end

-- check_dependencies(b): may batch b run yet? It has two kinds of dependencies, each in a
-- field of its hash, both as raw 16-byte ids back to back (the uids frame's layout):
--   'after'    tasks. A task's hash 't:<raw uid>' tells whether it exists ('batch' set),
--              has finished ('finished_at' set) and succeeded ('success' = '1').
--   'after_b'  batches. A batch is judged by its counts: met when all its n tasks are
--              'done', failed as soon as one is failed / cancelled / lost (it can then
--              never be all done).
-- Either field may be empty (no dependency of that kind). Returns one of:
--   'failed', reason                 a dependency is unknown / expired, or did not succeed
--   'held', nil, pending, pending_b  some have not finished: pending = those tasks' raw
--                                    uids, pending_b = those batches' raw ids
--   'queued'                         every dependency succeeded (or there are none)
local function check_dependencies(b)
  local pending = {}
  local after = redis.call('HGET', bkey(b), 'after') or ''
  -- i = 1, 17, 33, ...: the first byte of each 16-byte uid (Lua strings are 1-based)
  for i = 1, #after, 16 do
    local u = string.sub(after, i, i + 15)
    local h = redis.call('HMGET', P .. 't:' .. u, 'batch', 'finished_at', 'success')
    if not h[1] or (h[2] and h[3] ~= '1') then
      return 'failed', 'dependency ' .. tohex(u) .. ' did not succeed'
    end
    if not h[2] then table.insert(pending, u) end
  end
  local pending_b = {}
  local after_b = redis.call('HGET', bkey(b), 'after_b') or ''
  -- i = 1, 17, 33, ...: the first byte of each 16-byte batch id
  for i = 1, #after_b, 16 do
    local d = string.sub(after_b, i, i + 15)
    local h = redis.call('HMGET', bkey(d), 'n', 'done', 'failed', 'cancelled', 'lost')
    if not h[1] then
      return 'failed', 'dependency batch ' .. tohex(d) .. ' is gone'
    end
    local bad = (tonumber(h[3]) or 0) + (tonumber(h[4]) or 0) + (tonumber(h[5]) or 0)
    if bad > 0 then
      return 'failed', 'dependency batch ' .. tohex(d) .. ' did not succeed'
    end
    if (tonumber(h[2]) or 0) < tonumber(h[1]) then table.insert(pending_b, d) end
  end
  if #pending > 0 or #pending_b > 0 then return 'held', nil, pending, pending_b end
  return 'queued'
end

-- batch_keys(b): every key that belongs to batch b -- its hash, its state, attempts and
-- doorbell keys, and its nf frame keys (':f0' .. ':f<nf-1>'). Used to give them all an
-- expiry once every task of the batch has finished.
local function batch_keys(b)
  local bk = bkey(b)
  local keys = {bk, bk .. ':s', bk .. ':a', bk .. ':w'}
  local nf = tonumber(redis.call('HGET', bk, 'nf') or '0')
  for i = 0, nf - 1 do table.insert(keys, bk .. ':f' .. i) end
  return keys
end

-- move_rows(b, rows, target, fields): THE state change. Every other piece of code that
-- changes a task's state goes through here.
--   b       the batch id
--   rows    list of row numbers to move
--   target  function(i) -> the state rows[i] should move to
--   fields  function(i) -> for a row moving to a terminal state, its result as
--           {success '1'/'0', payload, error}, or nil to use the defaults (success when the
--           target is 'done', and the call's common error text)
-- Steps:
--   1. For each row: skip it if it is out of range or listed twice; read its current state;
--      keep it only if ALLOWED[current][target]. Remember the kept rows (moved), their
--      targets (moved_to) and their position in the argument list (moved_i, for fields()).
--      A row whose state actually changes gets its new code set in the state array, and the
--      per-state counts in the batch hash are adjusted (delta: state -> +n / -n).
--      A move to the same state (e.g. submitted -> submitted) counts as moved but changes
--      nothing.
--   2. Write the state array and the counts.
--   3. For each row that just became terminal: write its result into its task hash
--      't:<uid>' and give that an expiry; ring the task's doorbell 'w:<uid>' (a list push
--      that wakes anyone blocked waiting for the task); and collect the batches that wait
--      on this task ('rdeps:<uid>') into `work`, to settle at the end of the script.
--   4. Batches that wait on this whole batch ('rdeps_b:<batch>') are collected into
--      `work` too, when the batch's outcome is now known: a row ended other than 'done'
--      (the dependents fail), or every row has finished. The set is then deleted.
--   5. If every row of the batch is now terminal: ring the batch doorbell ':w' and give
--      all the batch's keys an expiry.
-- Returns two lists: the rows moved and the state each moved to.
local function move_rows(b, rows, target, fields)
  local bk = bkey(b)
  local n = tonumber(redis.call('HGET', bk, 'n') or '0')
  local moved, moved_to, moved_i = {}, {}, {}
  if n == 0 then return moved, moved_to end  -- unknown batch (or already expired)
  local st = open_arr(bk .. ':s', #rows)
  local delta, nterm = {}, 0
  for i, r in ipairs(rows) do
    -- st.changes[r] ~= nil: the row is listed twice (e.g. `el cancel A A`); moving it again
    -- would read its old state (not yet written) and count the move twice
    if st.changes[r] == nil then
      local from, t = NAME[arr_get(st, r)], target(i)
      -- ALLOWED[from] is nil for a terminal state: it has no moves
      if ALLOWED[from] and ALLOWED[from][t] then
        table.insert(moved, r); table.insert(moved_to, t); table.insert(moved_i, i)
        if from ~= t then
          arr_set(st, r, CODE[t])
          delta[from] = (delta[from] or 0) - 1
          delta[t] = (delta[t] or 0) + 1
          if TERMINAL[t] then nterm = nterm + 1 end
        end
      end
    end
  end
  arr_flush(st)
  for s, d in pairs(delta) do redis.call('HINCRBY', bk, s, d) end
  if nterm == 0 then return moved, moved_to end

  local uid_of = uid_reader(b, nterm)
  local bad = false  -- a row of this batch just ended other than 'done'
  for i, r in ipairs(moved) do
    local t = moved_to[i]
    -- st.changes[r]: the state really changed (not a same-state move)
    if TERMINAL[t] and st.changes[r] then
      if t ~= 'done' then bad = true end
      local u = uid_of(r)
      local tk, w = P .. 't:' .. u, P .. 'w:' .. u
      local f = fields(moved_i[i])
      if f then
        redis.call('HSET', tk, 'finished_at', now, 'success', f[1], 'result', f[2],
                   'error', f[3])
      else
        redis.call('HSET', tk, 'finished_at', now, 'success', t == 'done' and '1' or '0',
                   'error', common_err)
      end
      redis.call('EXPIRE', tk, ttl)
      redis.call('LPUSH', w, '1')
      redis.call('EXPIRE', w, ttl)
      local rd = P .. 'rdeps:' .. u
      for _, d in ipairs(redis.call('SMEMBERS', rd)) do table.insert(work, d) end
      redis.call('DEL', rd)
    end
  end
  -- finished rows of the batch = the sum of its terminal-state counts
  local h = redis.call('HMGET', bk, 'done', 'failed', 'cancelled', 'lost')
  local fin = (tonumber(h[1]) or 0) + (tonumber(h[2]) or 0)
            + (tonumber(h[3]) or 0) + (tonumber(h[4]) or 0)
  if bad or fin == n then
    local rd = P .. 'rdeps_b:' .. b
    for _, d in ipairs(redis.call('SMEMBERS', rd)) do table.insert(work, d) end
    redis.call('DEL', rd)
  end
  if fin == n then
    redis.call('LPUSH', bk .. ':w', '1')
    for _, k in ipairs(batch_keys(b)) do redis.call('EXPIRE', k, ttl) end
  end
  return moved, moved_to
end

-- Ready-made `target` / `fields` arguments for move_rows:
--   same(t)  every row moves to state t
--   none     no per-row result fields (use the defaults)
local function same(t) return function() return t end end
local function none() return nil end

-- rows_str(rows, n): the rows for the answer to Python: '*' when the list holds all n rows
-- of the batch (saves sending a long list), else the rows joined with commas.
local function rows_str(rows, n)
  if #rows == n then return '*' end
  return table.concat(rows, ',')
end

-- enqueue(b, rows, n): add an entry to the work queue (the stream 'el:q', id chosen by
-- Redis with '*') so a bridge takes these rows of batch b. The entry's 'rows' field is ''
-- when it is the whole batch, else the comma list of rows.
local function enqueue(b, rows, n)
  redis.call('XADD', P .. 'q', '*', 'batch', b, 'rows', #rows == n and '' or table.concat(rows, ','))
end

-- settle(b): batch b is held (waiting on dependencies) and one of them just finished.
-- Check again: if a dependency is still running, keep it held; otherwise take it off the
-- held set and move all its rows to queued (and add a work-queue entry for them), or to
-- failed (with the reason as the error) if a dependency did not succeed. Failing it can
-- finish other tasks, which add their own dependents to `work` in turn.
local function settle(b)
  if redis.call('SISMEMBER', P .. 'held', b) == 0 then return end
  local verdict, why = check_dependencies(b)
  if verdict == 'held' then return end
  redis.call('SREM', P .. 'held', b)
  local n = tonumber(redis.call('HGET', bkey(b), 'n') or '0')
  local rows = all_rows(n)
  if verdict == 'queued' then
    local moved = move_rows(b, rows, same('queued'), none)
    if #moved > 0 then enqueue(b, moved, n) end
  else
    common_err = why
    move_rows(b, rows, same('failed'), none)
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
-- 'after', ...). Here the batch gets its state array, which also marks it as existing
-- (Python refused the put if the batch existed). check_dependencies decides the first state of every row:
--   failed: a dependency did not succeed. The state array starts as all zeros (= 'new')
--           and move_rows moves every row to failed, so results, counts and doorbells are
--           written exactly as for any failure.
--   queued / held: no row can have finished yet, so the state array is built directly as
--           one string: the state's code repeated n times (one byte per row), and the
--           state's count is set to n. A queued
--           batch gets one work-queue entry for all its rows; a held one goes in the
--           'held' set and is registered with every unfinished dependency -- a task's
--           'rdeps:<uid>', a batch's 'rdeps_b:<batch>' -- so that its finishing settles it.
-- The batch is also added to 'idx' (batch ids by time, for `el ls`).
if create then
  local n = tonumber(redis.call('HGET', bk, 'n'))
  local verdict, why, pending, pending_b = check_dependencies(batch)
  redis.call('ZADD', P .. 'idx', now, batch)
  if verdict == 'failed' then
    redis.call('SET', bk .. ':s', string.rep('\\0', n))
    common_err = why
    move_rows(batch, all_rows(n), same('failed'), none)
  else
    local c = CODE[verdict]
    redis.call('SET', bk .. ':s', string.rep(string.char(c), n))
    redis.call('HSET', bk, verdict, n)
    if verdict == 'held' then
      redis.call('SADD', P .. 'held', batch)
      for _, u in ipairs(pending) do redis.call('SADD', P .. 'rdeps:' .. u, batch) end
      for _, d in ipairs(pending_b) do redis.call('SADD', P .. 'rdeps_b:' .. d, batch) end
    else
      redis.call('XADD', P .. 'q', '*', 'batch', batch, 'rows', '')
    end
  end
  out = {1}
else
  local n = tonumber(redis.call('HGET', bk, 'n') or '0')
  local rows = parse_rows(rows_arg, n)
  if to == 'submitted' then
    -- TAKE. A bridge took this batch's work-queue entry (the rows it lists) and will send
    -- them to the node right after. Each row's target is decided first:
    --   failed     the batch was put in another task format than the bridge reads (fmt)
    --   lost       the row was already sent max_attempts times (its attempts byte)
    --   submitted  otherwise
    -- move_rows applies them; a row that is no longer queued (e.g. cancelled since the
    -- entry was added) is simply not moved. Every row that did move to submitted gets one
    -- more attempt (a byte: max_attempts is below 256).
    -- Answer: if no row is to be sent, the entry is acked here and {0, '', n} returned.
    -- Otherwise {count, rows, n, frame 0, frame 1, ...}: the bridge sends the frames
    -- (selecting the rows if not all of them went) and acks the entry once those finish.
    local fmt_ok = fmt == redis.call('HGET', bk, 'fmt')
    local at = open_arr(bk .. ':a', #rows)
    local targets, errs = {}, {}
    for i, r in ipairs(rows) do
      local tries = arr_get(at, r)
      if not fmt_ok then
        targets[i] = 'failed'
        errs[i] = 'task format mismatch: ' .. redis.call('HGET', bk, 'fmt') .. ' != ' .. fmt
      elseif tries >= max_attempts then
        targets[i] = 'lost'
        errs[i] = 'lost after ' .. tries .. ' attempt(s)'
      else
        targets[i] = 'submitted'
      end
    end
    local moved, moved_to = move_rows(batch, rows,
      function(i) return targets[i] end,
      function(i) return errs[i] and {'0', '', errs[i]} or nil end)
    local sent = {}
    for i, r in ipairs(moved) do
      if moved_to[i] == 'submitted' then
        table.insert(sent, r)
        arr_set(at, r, arr_get(at, r) + 1)
      end
    end
    arr_flush(at)
    if #sent == 0 then
      ack(split(acks))
      out = {0, '', n}
    else
      out = {#sent, rows_str(sent, n), n}
      local nf = tonumber(redis.call('HGET', bk, 'nf'))
      for i = 0, nf - 1 do table.insert(out, redis.call('GET', bk .. ':f' .. i)) end
    end
  else
    -- EVERY OTHER MOVE. With a target state (ARGV 2) every row moves to it: release
    -- (back to queued, when a send failed or the node was lost), cancel, and so on. With
    -- ARGV 2 = '' each row has its own target and result fields in ARGV 11.. (four values
    -- per row: to, success, payload, error) -- that is how results are written (complete).
    -- A release puts the rows that moved back on the work queue as a new entry. The
    -- entries in `acks` are then acknowledged (their rows are finished or re-queued).
    local target, fields = same(to), none
    if to == '' then
      -- row i's four values start at ARGV[11 + 4 * (i - 1)]
      target = function(i) return ARGV[11 + (i - 1) * 4] end
      fields = function(i)
        local j = 11 + (i - 1) * 4
        return {ARGV[j + 1], ARGV[j + 2], ARGV[j + 3]}
      end
    end
    local moved = move_rows(batch, rows, target, fields)
    if to == 'queued' and #moved > 0 then enqueue(batch, moved, n) end  -- release
    ack(split(acks))
    out = {#moved, rows_str(moved, n), n}
  end
end

-- Settle the batches waiting on tasks that finished in this call. settle() can finish more
-- tasks (failing a batch), which push their own dependents onto `work`, so loop until it
-- is empty. All of it happens inside this one atomic call.
while #work > 0 do settle(table.remove(work)) end
return out
"""
)

# _INDEX: write the task index 't:<raw uid>' -> {batch (raw), row} for rows lo .. hi-1 of a batch
# being put. The uids come from the batch's uids frame (key ':f2', 16 bytes per row), which
# Python wrote just before, so the uids are never sent twice. Python calls this in chunks
# of _INDEX_CHUNK rows so no single call blocks Redis for long. It is not a state change
# (the batch has no states yet: _MOVE create runs after the last chunk). ARGV: batch, lo,
# hi (batch raw). Answer: the number of rows indexed.
_INDEX = (
    _LUA_COMMON
    + """
local b, lo, hi = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3])
-- One read of the rows' uids: bytes 16*lo .. 16*hi - 1 of the uids frame (GETRANGE's end
-- is inclusive).
local col = redis.call('GETRANGE', bkey(b) .. ':f2', lo * 16, hi * 16 - 1)
for r = lo, hi - 1 do
  -- row r's uid starts at byte 16 * (r - lo) of `col` (+ 1: Lua strings are 1-based)
  local k = (r - lo) * 16
  redis.call('HSET', P .. 't:' .. string.sub(col, k + 1, k + 16), 'batch', b, 'row', r)
end
return hi - lo
"""
)

# _READ: read the records of tasks given by raw uid, in one call. A task's facts are spread
# over keys: its own hash 't:<uid>' (batch, row, and once finished success / error /
# finished_at / result), the batch's state and attempts arrays (one cell per row), and the
# batch hash (after, submitted_at, shared by the batch's tasks). This gathers them.
# ARGV: with_result ('1' to include the result payload, which can be big), then the raw
# uids. Answer: a flat list, _READ_FIELDS values per uid, in order: batch (raw), row, state code,
# attempts, success, error, finished_at, after, submitted_at, result, after_b. A value that
# is missing is false (None in Python); an unknown task gives eleven falses.
_READ_FIELDS = 11
_READ = (
    _LUA_COMMON
    + """
local with_result = ARGV[1] == '1'
local out = {}
for i = 2, #ARGV do
  local tk = P .. 't:' .. ARGV[i]
  -- h[1..6] = batch, row, success, error, finished_at, result. Without with_result the
  -- 6th field asked for is 'batch' again, a cheap placeholder that is never returned.
  local h = redis.call('HMGET', tk, 'batch', 'row', 'success', 'error', 'finished_at',
                       with_result and 'result' or 'batch')
  if not h[1] then  -- unknown task (never put, or expired): eleven falses keep the alignment
    for _ = 1, 11 do table.insert(out, false) end
  else
    -- the task's state and attempts (one byte each) at its row of the batch's
    -- arrays, then the per-batch fields
    local bk, r = bkey(h[1]), tonumber(h[2])
    local code = redis.call('BITFIELD', bk .. ':s', 'GET', 'u8', '#' .. r)[1]
    local tries = redis.call('BITFIELD', bk .. ':a', 'GET', 'u8', '#' .. r)[1]
    local b = redis.call('HMGET', bk, 'after', 'submitted_at', 'after_b')
    table.insert(out, h[1]); table.insert(out, r); table.insert(out, code)
    table.insert(out, tries); table.insert(out, h[3] or false); table.insert(out, h[4] or false)
    table.insert(out, h[5] or false); table.insert(out, b[1] or false)
    table.insert(out, b[2] or false)
    table.insert(out, with_result and (h[6] or false) or false)
    table.insert(out, b[3] or false)
  end
end
return out
"""
)

_SCRIPTS = {"move": _MOVE, "index": _INDEX, "read": _READ}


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


def _states(arr: bytes, n: int) -> np.ndarray:
    """Per-row state codes of a batch's state array (one byte per row; missing rows: 0)."""
    codes = np.frombuffer(arr, dtype=np.uint8)
    out = np.zeros(n, dtype=np.uint8)
    out[: min(n, len(codes))] = codes[:n]
    return out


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
    def _task_key(uid: bytes) -> bytes:
        return _PREFIX.encode() + b"t:" + uid

    @staticmethod
    def _doorbell_key(uid: bytes) -> bytes:
        return _PREFIX.encode() + b"w:" + uid

    @staticmethod
    def _batch_key(batch: str, suffix: str = "") -> bytes:
        """The key of batch ``batch`` (its 32-hex id) plus ``suffix``: ``el:b:<16 raw
        bytes><suffix>``."""
        return _PREFIX.encode() + b"b:" + _braw(batch) + suffix.encode()

    # ------------------------------------------------------------------ moves

    def _add_move(self, p, batch: str, to: Optional[TaskState], rows="*", *, acks=(),
                  max_attempts: int = 0, fmt: str = "", create: bool = False, error: str = "",
                  per_row: Sequence[tuple] = ()) -> None:  # fmt: skip
        """Queue one `_MOVE` on pipeline ``p``: ``rows`` (``"*"`` or row numbers) of ``batch``
        to ``to`` (None: per row, from ``per_row`` = ``(to, success, payload, error)`` each);
        ``acks``: work-queue entries to ack. The batch goes to the script raw."""
        if not isinstance(rows, str):
            rows = ",".join(str(int(r)) for r in rows)
        flat = [x for t, ok, payload, err in per_row for x in (t.value, int(ok), payload, err)]
        p.evalsha(self._sha["move"], 0, _braw(batch), to.value if to is not None else "", rows,
                  ",".join(acks), self.result_ttl, time.time(), max_attempts, fmt,
                  int(create), error, *flat)  # fmt: skip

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
        """The moved rows of a `_MOVE` answer: None for all (``'*'``)."""
        s = _to_str(res[1]) or ""
        if s == "*":
            return None
        return np.array([int(x) for x in s.split(",") if x], dtype=np.int64)

    # ------------------------------------------------------------------ producers

    def put(self, frames, batch, after=()) -> List[str]:
        from ensemble_launcher.comm.messages import TaskUpdate
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        frames = [bytes(f) for f in frames]
        update = TaskUpdate.from_byte_array(frames)
        n = update.ntasks
        if n == 0:
            raise ValueError("a batch needs at least one task")
        uids = update.uids()
        if _uid(batch) is None:
            raise ValueError(f"a batch id is 32 hex characters (new_batch_id), not {batch!r}")
        after = list(after)
        dep_uids, dep_batches = [], []
        # A dep is a task or a batch already in the mailbox (both ids are 32 hex characters:
        # which one is found by looking), checked before anything is written. Both are
        # stored raw, 16 bytes each: tasks in 'after', batches in 'after_b'.
        if after:
            raw = [_uid(d) for d in after]
            bad = [d for d, u in zip(after, raw) if u is None]
            if bad:
                raise KeyError(f"unknown dependency {bad[0]}")
            with self.r.pipeline(transaction=False) as p:
                for d, u in zip(after, raw):
                    p.exists(self._task_key(u))
                    p.exists(self._batch_key(d, ":s"))
                found = p.execute()
            for i, (d, u) in enumerate(zip(after, raw)):
                if found[2 * i]:
                    dep_uids.append(u)
                elif found[2 * i + 1]:
                    dep_batches.append(u)
                else:
                    raise KeyError(f"unknown dependency {d}")
        bk = self._batch_key(batch)
        if self.r.exists(bk, bk + b":s"):
            raise ValueError(f"batch {batch} already exists")

        def build(p):
            for i, f in enumerate(frames):
                p.set(self._batch_key(batch, f":f{i}"), f)
            p.hset(bk, mapping={"n": n, "nf": len(frames), "fmt": TASK_FORMAT,
                                "after": b"".join(dep_uids), "after_b": b"".join(dep_batches),
                                "submitted_at": time.time()})  # fmt: skip
            for lo in range(0, n, _INDEX_CHUNK):
                p.evalsha(self._sha["index"], 0, _braw(batch), lo, min(lo + _INDEX_CHUNK, n))
            self._add_move(p, batch, TaskState.QUEUED, create=True)

        self._run(build)
        return [u.hex() for u in uids]

    def _locate(self, ids: Sequence[str]) -> List[Optional[Tuple[str, int]]]:
        """``(batch, row)`` per task id (None: unknown or expired)."""
        uids = [_uid(i) for i in ids]
        with self.r.pipeline(transaction=False) as p:
            for u in uids:
                if u is not None:
                    p.hmget(self._task_key(u), "batch", "row")
            found = iter(p.execute())
        out = []
        for u in uids:
            h = next(found) if u is not None else (None, None)
            out.append(None if h[0] is None else (_bhex(h[0]), int(h[1])))
        return out

    def cancel(self, ids) -> List[bool]:
        ids = list(ids)
        where = self._locate(ids)
        by_batch: Dict[str, List[int]] = defaultdict(list)
        for loc in where:
            if loc is not None:
                by_batch[loc[0]].append(loc[1])
        batches = list(by_batch)
        res = self._run(lambda p: [
            self._add_move(p, b, TaskState.CANCELLED, by_batch[b], error="cancelled")
            for b in batches
        ])  # fmt: skip
        moved = set()
        for b, r in zip(batches, res):
            rows = self._moved_rows(r)
            moved.update((b, int(x)) for x in (by_batch[b] if rows is None else rows))
        return [loc is not None and loc in moved for loc in where]

    # ------------------------------------------------------------------ readers

    def _records(self, ids, with_task: bool) -> List[Optional[MailboxRecord]]:
        ids = list(ids)
        uids = [_uid(i) for i in ids]
        known = [u for u in uids if u is not None]
        flat = []
        if known:
            flat = self._run(lambda p: p.evalsha(self._sha["read"], 0, int(with_task), *known))[0]
        rows = iter([flat[i : i + _READ_FIELDS] for i in range(0, len(flat), _READ_FIELDS)])
        out = []
        for id, u in zip(ids, uids):
            v = next(rows) if u is not None else [None]
            # unknown (or expired), or code 0: indexed by a put not finished yet
            if not v[0] or not v[2]:
                out.append(None)
                continue
            batch, row, code, tries, succ, err, fin, after, sub, result, after_b = v
            deps = after + after_b  # raw ids, 16 bytes each
            succ = _to_str(succ)
            out.append(MailboxRecord(
                id=id,
                batch=_bhex(batch),
                row=int(row),
                state=CODE_STATE[int(code)],
                attempts=int(tries),
                submitted_at=float(sub) if sub else None,
                finished_at=float(fin) if fin else None,
                after=[bytes(deps[i : i + _UID]).hex() for i in range(0, len(deps), _UID)],
                success=None if succ is None else succ == "1",
                result=result or None,
                error=_to_str(err) or None,
            ))  # fmt: skip
        return out

    def status(self, ids, with_task: bool = False):
        return self._records(ids, with_task)

    def _wait_for_doorbell(self, bell, deadline: Optional[float]) -> bool:
        """Block until doorbell ``bell`` has rung or ``deadline`` passes; whether it rang.
        The caller first checks that the task (or batch) exists: an unknown one's bell
        never rings. ``BLMOVE bell bell`` is a move from the list to itself: it blocks while
        the list is empty (or the key missing) and, once rung, rotates the token in place, so
        the token, the key and its expiry stay and every waiter sees it; a bell already rung
        returns at once. In bounded chunks: the client's socket timeout would cut an endless
        block, and a ring still wakes us at once."""
        while True:
            block = _WAIT_CHUNK_S
            if deadline is not None:
                block = min(block, deadline - time.monotonic())
                if block <= 0:
                    return False
            if self.r.blmove(bell, bell, block, "RIGHT", "LEFT") is not None:
                return True

    def wait(self, ids, timeout: Optional[float] = None):
        ids = list(ids)
        deadline = None if timeout is None else time.monotonic() + timeout
        # One round trip: does each task exist, and has its bell rung (LMOVE: the
        # non-blocking rotate)? Only tasks that exist and haven't finished are waited on.
        uids = [u for u in (_uid(i) for i in ids) if u is not None]
        with self.r.pipeline(transaction=False) as p:
            for u in uids:
                p.exists(self._task_key(u))
                p.lmove(self._doorbell_key(u), self._doorbell_key(u), "RIGHT", "LEFT")
            res = p.execute()
        open_uids = [u for u, exists, rung in zip(uids, res[::2], res[1::2]) if exists and not rung]
        for u in open_uids:
            if not self._wait_for_doorbell(self._doorbell_key(u), deadline):
                break  # timed out
        return self._records(ids, with_task=True)

    def list(self, state=None, limit: int = 100) -> List[MailboxRecord]:
        out: List[MailboxRecord] = []
        start, page = 0, 20
        while len(out) < limit:
            raw = self.r.zrevrange(self._idx, start, start + page - 1)
            if not raw:
                break
            batches = [_bhex(b) for b in raw]
            start += page
            with self.r.pipeline(transaction=False) as p:
                for b in batches:
                    p.hget(self._batch_key(b), "n")
                    p.get(self._batch_key(b, ":s"))
                res = p.execute()
            gone = [b for b, n in zip(raw, res[::2]) if n is None]
            if gone:
                self.r.zrem(self._idx, *gone)  # expired batches
                start -= len(gone)
            for b, n, bits in zip(batches, res[::2], res[1::2]):
                if n is None:
                    continue
                codes = _states(bits, int(n))
                rows = np.arange(int(n))[::-1]  # newest first
                if state is not None:
                    rows = rows[codes[rows] == STATE_CODE[state]]
                rows = rows[: limit - len(out)]
                if len(rows) == 0:
                    continue
                with self.r.pipeline(transaction=False) as p:
                    for r in rows:
                        p.getrange(self._batch_key(b, f":f{_FRAME_UIDS}"), int(r) * _UID,
                                   int(r) * _UID + _UID - 1)  # fmt: skip
                    ids = [u.hex() for u in p.execute()]
                out.extend(r for r in self._records(ids, with_task=False)
                           if r is not None and (state is None or r.state == state))  # fmt: skip
                if len(out) >= limit:
                    break
        return out[:limit]

    def task_info(self, records) -> List[Dict]:
        from ensemble_launcher.ensemble.ensemble import (
            META_DTYPE,
            decode_meta_array,
            meta_row_values,
        )

        size = META_DTYPE.itemsize
        with self.r.pipeline(transaction=False) as p:
            for rec in records:
                if rec is not None:
                    p.getrange(self._batch_key(rec.batch, f":f{_FRAME_META}"), rec.row * size,
                               rec.row * size + size - 1)  # fmt: skip
            metas = iter(p.execute())
        return [
            info_dict(meta_row_values(decode_meta_array(next(metas)), 0)) if rec is not None else {}
            for rec in records
        ]

    def task(self, id: str):
        from ensemble_launcher.ensemble.ensemble import META_DTYPE, decode_task

        (loc,) = self._locate([id])
        if loc is None:
            return None
        batch, row = loc
        size = META_DTYPE.itemsize
        with self.r.pipeline(transaction=False) as p:
            p.getrange(
                self._batch_key(batch, f":f{_FRAME_META}"), row * size, row * size + size - 1
            )
            p.getrange(self._batch_key(batch, f":f{_FRAME_DEEP_OFF}"), row * 8, row * 8 + 15)
            meta, off = p.execute()
        start, end = np.frombuffer(off, dtype=np.int64)
        deep = self.r.getrange(self._batch_key(batch, f":f{_FRAME_DEEP}"), int(start), int(end) - 1)
        return decode_task(_uid(id), meta, deep)

    # ------------------------------------------------------------------ batches

    def batch_status(self, batch: str) -> Optional[BatchInfo]:
        # Only the fields used: 'after' / 'after_b' hold raw ids, which don't decode as text.
        states = [s for s in TaskState if s != TaskState.NEW]
        fields = ["n", "submitted_at"] + [s.value for s in states]
        with self.r.pipeline(transaction=False) as p:
            p.hmget(self._batch_key(batch), fields)
            p.exists(self._batch_key(batch, ":s"))
            vals, has_states = p.execute()
        if vals[0] is None or not has_states:
            return None
        counts = {s: int(v or 0) for s, v in zip(states, vals[2:])}
        return BatchInfo(id=batch, n=int(vals[0]), counts=counts,
                         submitted_at=float(vals[1]) if vals[1] else None)  # fmt: skip

    def batch_tasks(self, batch, state=None, offset: int = 0, limit=None):
        with self.r.pipeline(transaction=False) as p:
            p.hget(self._batch_key(batch), "n")
            p.get(self._batch_key(batch, ":s"))
            n, bits = p.execute()
        if n is None or bits is None:
            return []
        codes = _states(bits, int(n))
        rows = np.arange(offset, int(n))
        if state is not None:
            rows = rows[codes[rows] == STATE_CODE[state]]
        if limit is not None:
            rows = rows[:limit]
        if len(rows) == 0:
            return []
        fk = self._batch_key(batch, f":f{_FRAME_UIDS}")
        if len(rows) > 1000:
            col = self.r.get(fk) or b""
            uids = [col[int(r) * _UID : int(r) * _UID + _UID] for r in rows]
        else:
            with self.r.pipeline(transaction=False) as p:
                for r in rows:
                    p.getrange(fk, int(r) * _UID, int(r) * _UID + _UID - 1)
                uids = p.execute()
        return [(u.hex(), CODE_STATE[int(codes[r])]) for u, r in zip(uids, rows)]

    def wait_batch(self, batch: str, timeout: Optional[float] = None) -> Optional[BatchInfo]:
        deadline = None if timeout is None else time.monotonic() + timeout
        if self.batch_status(batch) is None:
            return None
        self._wait_for_doorbell(self._batch_key(batch, ":w"), deadline)
        return self.batch_status(batch)

    def cancel_batch(self, batch: str) -> Optional[Tuple[int, int]]:
        info = self.batch_status(batch)
        if info is None:
            return None
        (res,) = self._run(
            lambda p: self._add_move(p, batch, TaskState.CANCELLED, "*", error="cancelled")
        )
        return int(res[0]), info.n

    # ------------------------------------------------------------------ the bridge

    def _take_entries(self, entries: List[Tuple[str, str, str]], max_attempts: int) -> List[Claim]:
        """Claims for ``(entry, batch, rows)`` this consumer now owns: the take move per
        entry. An entry with nothing left to send is acked by the move and gives no claim."""
        from ensemble_launcher.ensemble.ensemble import TASK_FORMAT

        res = self._run(lambda p: [
            self._add_move(p, batch, TaskState.SUBMITTED, rows or "*", acks=[entry],
                           max_attempts=max_attempts, fmt=TASK_FORMAT)
            for entry, batch, rows in entries
        ])  # fmt: skip
        claims = []
        for (entry, batch, _), r in zip(entries, res):
            if int(r[0]) == 0:
                continue
            claims.append(Claim(entry=entry, batch=batch, frames=list(r[3:]),
                                rows=self._moved_rows(r), n=int(r[2])))  # fmt: skip
        return claims

    @staticmethod
    def _entries(items) -> List[Tuple[str, str, str]]:
        """``(entry, batch, rows)`` of stream items. An item without fields is an entry
        deleted from the stream, which Redis < 7 still hands to XCLAIM: skipped."""
        return [(_to_str(entry), _bhex(fields[b"batch"]), _to_str(fields[b"rows"]))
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

    def complete(self, outcomes: Sequence[Outcome]) -> None:
        by_batch: Dict[str, List[Outcome]] = defaultdict(list)
        for o in outcomes:
            by_batch[o.batch].append(o)
        self._run(lambda p: [
            self._add_move(p, b, None, [o.row for o in os],
                           acks=[o.entry for o in os if o.entry],
                           per_row=[(o.state, o.success, o.payload, "") for o in os])
            for b, os in by_batch.items()
        ])  # fmt: skip

    def release(self, items) -> None:
        by_batch: Dict[str, Tuple[List[str], List[int]]] = defaultdict(lambda: ([], []))
        for entry, batch, rows in items:
            entries, rs = by_batch[batch]
            entries.append(entry)
            rs.extend(int(r) for r in rows)
        self._run(lambda p: [
            self._add_move(p, b, TaskState.QUEUED, rs, acks=entries)
            for b, (entries, rs) in by_batch.items()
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
        entries: List[Tuple[str, str, str]] = []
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
