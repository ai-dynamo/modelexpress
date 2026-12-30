-- Helpers shared by the fan-out scripts. Redis EVAL has no `require`, so
-- redis.rs prepends this chunk to each script when the script is built.
--
-- Rank-paired candidates come from the P2P registry. In the opt-in checkpoint
-- namespace the last cold release also commits a snapshot hash and a sorted
-- set of per-rank heartbeats, in the same slot as the assignment.
-- Every script declares the keys it uses, all under one {model:rev} hash tag.
--
-- Per group:
--
-- xfer_n:    hash, source replica -> pulls in flight from it (at most c)
-- inflight:  hash, pulls in flight under "<mx_source_id>" for all pulls and
--            "<mx_source_id>|<domain>" for pulls from sources in that domain,
--            so a poll can WAIT without scanning when every peer is full
-- cold:      hash, "<pool>|<domain>" -> cold starts in flight (at most k)
-- suspect:   hash, source replica -> "|"-separated "<unix ms>,<replica>"
--            reports of a failed pull from it; reports older than
--            REPORT_WINDOW_MS are ignored, and the hash expires one window
--            after the last report
-- expiries:  zset, assigned replica -> the earlier of its lease expiry and
--            deadline (unix ms), so a sweep finds every assignment to revoke
--            with one range query
-- seq:       counter for assignment ids
--
-- Per replica, named by its replica_key <r>:
--
-- replica:<r>:    hash, the replica's state: mx_source_id, domain,
--                 enforcement, world, pool, attempt, and while assigned:
--                 decision (PULL, COLD, or EXISTING for sources without a
--                 replica key, which takes no slot), source (the source
--                 replica for PULL, the pool for COLD), peer_domain (the
--                 pulled-from peer's domain, for inflight), assignment_id,
--                 lease_expiry, deadline
-- ranks_done:<r>: set, ranks that reported SUCCESS on the current assignment
-- tried:<r>:      set, sources it reported FAILED_SOURCE for
--
-- Replica keys and domains never contain "|"; redis.rs rejects them.

-- Distinct replicas that must report a source before every replica skips it.
local SUSPECT_THRESHOLD = 2
-- How long a report counts, so a source that recovered gets another chance.
local REPORT_WINDOW_MS = 600000
-- Lifetime of the per-replica keys, refreshed while the replica is active, so
-- a replica that never comes back is cleaned up. The state hash has no ttl
-- while it holds an assignment, since it records which slot to free.
-- Deadlines are capped below it.
local REPLICA_TTL_MS = 3600000
local MAX_INT = 9007199254740991

-- The first of the {index, min} specs whose ARGV is not a whole number of at
-- least min, as "ARGV[i]", or nil. The scripts check their arguments up front
-- and return {'BAD_ARGS', which}, so a caller that passes them out of order
-- fails instead of misbehaving.
local function bad_int_arg(specs)
  for _, spec in ipairs(specs) do
    local i, min = spec[1], spec[2]
    local n = tonumber(ARGV[i])
    if n == nil or n ~= math.floor(n) or n < min or n > MAX_INT then
      return 'ARGV[' .. i .. ']'
    end
  end
  return nil
end

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local function cold_field(pool, domain)
  return pool .. '|' .. domain
end

-- The inflight field a replica's fast path reads: its domain when it requires
-- it, else the total, since it may pull from any domain. enforcement is
-- 'REQUIRED', 'PREFERRED', or '' when the replica has no domain.
local function inflight_field(mx_source_id, domain, enforcement)
  if enforcement == 'REQUIRED' then
    return mx_source_id .. '|' .. domain
  end
  return mx_source_id
end

-- Counts a pull in the total and in the source's domain, which is known for
-- the domain key of the replica that pulls. Pulls by replicas without a domain,
-- or with a different domain key, are missing from a domain's count, so free
-- slots can look higher than they are; that only sends a poll to the full
-- scan. Pulls from a source that has just left READY still count until they
-- end, so for a moment free slots can also look lower and a poll may WAIT
-- once more than needed.
local function add_inflight(inflight_key, mx_source_id, peer_domain, n)
  local fields = {mx_source_id}
  if peer_domain ~= '' then
    fields[2] = mx_source_id .. '|' .. peer_domain
  end
  for i = 1, #fields do
    if redis.call('HINCRBY', inflight_key, fields[i], n) <= 0 then
      redis.call('HDEL', inflight_key, fields[i])
    end
  end
end

-- Reports of a source made within REPORT_WINDOW_MS, as {replica = unix ms}.
local function recent_reports(suspect_key, source, now)
  local list = redis.call('HGET', suspect_key, source)
  local reports = {}
  if list then
    for entry in string.gmatch(list, '[^|]+') do
      local ts, name = string.match(entry, '^(%d+),(.+)$')
      if ts and tonumber(ts) > now - REPORT_WINDOW_MS then
        reports[name] = tonumber(ts)
      end
    end
  end
  return reports
end

-- Records that replica failed to pull from source, dropping expired reports.
local function add_report(suspect_key, source, replica, now)
  local reports = recent_reports(suspect_key, source, now)
  reports[replica] = now
  local entries = {}
  for name, ts in pairs(reports) do
    entries[#entries + 1] = string.format('%d,%s', ts, name)
  end
  redis.call('HSET', suspect_key, source, table.concat(entries, '|'))
  -- Once no source has been reported for a whole window, every report in the
  -- hash has expired, so the hash goes with them.
  redis.call('PEXPIRE', suspect_key, REPORT_WINDOW_MS)
end

-- A source this replica may pull from: not one it failed with, and not
-- recently reported by SUSPECT_THRESHOLD or more replicas.
local function usable(tried_key, suspect_key, source, now)
  if redis.call('SISMEMBER', tried_key, source) == 1 then
    return false
  end
  local count = 0
  for _ in pairs(recent_reports(suspect_key, source, now)) do
    count = count + 1
  end
  return count < SUSPECT_THRESHOLD
end

local function decrement(hash_key, field)
  if redis.call('HINCRBY', hash_key, field, -1) <= 0 then
    redis.call('HDEL', hash_key, field)
  end
end

-- Ends the replica's current assignment and returns its slot. EXISTING holds
-- no slot. The state keeps the attempt count until the replica asks again, or
-- expires.
local function free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key,
    expiries_key, replica)
  local decision, source, domain, mx_source_id, peer_domain = unpack(redis.call('HMGET',
    replica_state_key, 'decision', 'source', 'domain', 'mx_source_id', 'peer_domain'))
  if decision == 'PULL' then
    decrement(xfer_key, source)
    add_inflight(inflight_key, mx_source_id, peer_domain or '', -1)
  elseif decision == 'COLD' then
    -- source is the pool the replica got, which is what take() counted.
    decrement(cold_key, cold_field(source, domain))
  end
  redis.call('HDEL', replica_state_key, 'decision', 'source', 'peer_domain', 'assignment_id',
    'lease_expiry', 'deadline', 'pending_snapshot', 'pinned_snapshot')
  redis.call('DEL', ranks_done_key)
  redis.call('ZREM', expiries_key, replica)
  redis.call('PEXPIRE', replica_state_key, REPLICA_TTL_MS)
end
