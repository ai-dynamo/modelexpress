-- Return the replica's assignment, or make one: a usable candidate peer with a
-- free slot, else the sources without a replica key when they cover every
-- rank, else a cold slot. Every rank of a replica gets the same assignment.
-- WAIT makes no assignment, though acquire may first revoke the replica's own
-- expired one.
--
-- The service passes the candidate peers: replicas of the same mx_source_id
-- with every rank READY in the P2P registry, excluding this replica. With a
-- REQUIRED domain only peers in it are passed; with a PREFERRED one, peers in
-- it are tried first.
--
-- KEYS[1]:  replica:<r> state hash
-- KEYS[2]:  tried:<r> set
-- KEYS[3]:  ranks_done:<r> set
-- KEYS[4]:  xfer_n hash
-- KEYS[5]:  inflight hash
-- KEYS[6]:  cold hash
-- KEYS[7]:  suspect hash
-- KEYS[8]:  expiries zset
-- KEYS[9]:  seq counter
-- Checkpoint mode only: KEYS[10..11] snapshot and heartbeat set, then
-- pairs of replica state and ranks_done keys to reap on behalf of dead jobs.
-- ARGV[1]:  replica_key
-- ARGV[2]:  mx_source_id
-- ARGV[3]:  transfer domain ('' for none)
-- ARGV[4]:  domain enforcement (REQUIRED, PREFERRED, or '' with no domain)
-- ARGV[5]:  replica world size
-- ARGV[6]:  worker rank
-- ARGV[7]:  cold pool
-- ARGV[8]:  max transfers per source (c)
-- ARGV[9]:  max cold starts per pool and domain (k)
-- ARGV[10]: lease ttl ms
-- ARGV[11]: assignment deadline ms, below REPLICA_TTL_MS
-- ARGV[12]: '1' when sources without a replica key (older clients) can serve
--           every rank, so the replica can load from them as without fan-out
-- ARGV[13]: cold election grace in ms (checkpoint requests only)
-- ARGV[14..]: candidates as "<source replica>|<domain>", where domain is the
--           source's "<key>=<value>" for this replica's domain key, or '' when
--           the replica has no domain or the source published no value for it
--
-- Returns {'OK', decision, source, assignment_id, ttl_ms, attempt} with
-- decision PULL (source = source replica), COLD (source = pool) or EXISTING
-- (load from sources without a replica key; source = ''), {'WAIT', attempt},
-- {'MISMATCH'} when the replica's state disagrees with the request, or
-- {'BAD_ARGS', which} when an argument is malformed.

local first_candidate = 14

local bad = bad_int_arg({{5, 1}, {6, 0}, {8, 1}, {9, 0}, {10, 1}, {11, 1}, {13, 0}})
if bad then
  return {'BAD_ARGS', bad}
end
if not (ARGV[4] == 'REQUIRED' or ARGV[4] == 'PREFERRED' or ARGV[4] == '')
    or (ARGV[3] == '') ~= (ARGV[4] == '') then
  return {'BAD_ARGS', 'ARGV[4]'}
end
if tonumber(ARGV[11]) >= REPLICA_TTL_MS then
  return {'BAD_ARGS', 'ARGV[11]'}
end
if ARGV[12] ~= '0' and ARGV[12] ~= '1' then
  return {'BAD_ARGS', 'ARGV[12]'}
end
local candidates = {}
for i = first_candidate, #ARGV do
  local source, source_domain = string.match(ARGV[i], '^([^|]+)|([^|]*)$')
  if not source then
    return {'BAD_ARGS', 'ARGV[' .. i .. ']'}
  end
  candidates[#candidates + 1] = {source, source_domain}
end

local replica_state_key, tried_key, ranks_done_key = KEYS[1], KEYS[2], KEYS[3]
local xfer_key, inflight_key, cold_key = KEYS[4], KEYS[5], KEYS[6]
local suspect_key, expiries_key, seq_key = KEYS[7], KEYS[8], KEYS[9]
local replica, mx_source_id, domain, enforcement = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local world, rank, pool = tonumber(ARGV[5]), tonumber(ARGV[6]), ARGV[7]
local max_xfer, max_cold = tonumber(ARGV[8]), tonumber(ARGV[9])
local ttl, deadline_ms = tonumber(ARGV[10]), tonumber(ARGV[11])
local existing_sources = ARGV[12] == '1'

if rank >= world then
  return {'MISMATCH'}
end

local now = now_ms()
if KEYS[10] then
  -- Recheck the score under the same lock as allocation. The worker may
  -- have renewed since the service listed the oldest reservations.
  for i = 12, #KEYS, 2 do
    local key = KEYS[i]
    local old = string.match(key, ':replica:([^:]+)$')
    local expiry = tonumber(redis.call('ZSCORE', expiries_key, old))
    if expiry and expiry <= now then
      free_slot(key, KEYS[i+1], xfer_key, inflight_key, cold_key, expiries_key, old)
    end
  end
  local owner = redis.call('HGET', KEYS[10], 'owner')
  if owner then
    local earliest = redis.call('ZRANGE', KEYS[11], 0, 0, 'WITHSCORES')
    if not earliest[2] or tonumber(earliest[2]) <= now then
      redis.call('DEL', KEYS[10], KEYS[11])
    elseif owner == replica then
      return {'MISMATCH'}
    else
      candidates[1] = {owner, domain}
    end
  end
end

-- Missing fields come back as false.
local stored_id, stored_domain, stored_enforcement, stored_world, stored_pool, stored_attempt,
    stored_decision, stored_source, stored_assignment_id, stored_lease_expiry,
    stored_deadline = unpack(
  redis.call('HMGET', replica_state_key, 'mx_source_id', 'domain', 'enforcement', 'world',
    'pool', 'attempt', 'decision', 'source', 'assignment_id', 'lease_expiry', 'deadline'))
if stored_id and (stored_id ~= mx_source_id or stored_domain ~= domain
    or stored_enforcement ~= enforcement or tonumber(stored_world) ~= world
    or stored_pool ~= pool) then
  return {'MISMATCH'}
end
local attempt = tonumber(stored_attempt) or 0

if stored_decision then
  local lease_expiry, deadline = tonumber(stored_lease_expiry), tonumber(stored_deadline)
  if lease_expiry > now and deadline > now then
    if KEYS[10] and stored_decision == 'PULL'
        and (not candidates[1] or candidates[1][1] ~= stored_source) then
      return {'STALE'}
    end
    return {'OK', stored_decision, stored_source, stored_assignment_id,
      tostring(math.min(lease_expiry, deadline) - now), tostring(attempt)}
  end
  -- Past its lease or deadline and not yet swept: revoke it here and decide
  -- again. Ranks still on it see STALE on their next renew or release.
  free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key, expiries_key,
    replica)
end

-- peer_domain is the pulled-from peer's domain, for inflight; '' for COLD and
-- EXISTING or when the peer published no value for this replica's domain key.
local function take(decision, source, peer_domain)
  if decision == 'PULL' then
    if KEYS[10] then
      -- Pin the publication under the same lock as the transfer reservation.
      redis.call('HSET', replica_state_key, 'pinned_snapshot',
        redis.call('HGET', KEYS[10], 'publication'))
    end
    redis.call('HINCRBY', xfer_key, source, 1)
    add_inflight(inflight_key, mx_source_id, peer_domain, 1)
  elseif decision == 'COLD' then
    redis.call('HINCRBY', cold_key, cold_field(source, domain), 1)
  end
  attempt = attempt + 1
  local assignment_id = now .. '-' .. redis.call('INCR', seq_key)
  local lease_expiry, deadline = now + ttl, now + deadline_ms
  redis.call('HSET', replica_state_key,
    'mx_source_id', mx_source_id, 'domain', domain, 'enforcement', enforcement,
    'world', world, 'pool', pool, 'attempt', attempt, 'decision', decision,
    'source', source, 'peer_domain', peer_domain, 'assignment_id', assignment_id,
    'lease_expiry', lease_expiry, 'deadline', deadline)
  if KEYS[10] then
    redis.call('HDEL', replica_state_key, 'cold_eligible_ms')
  end
  -- No ttl while assigned, so the slot can always be freed, however late.
  redis.call('PERSIST', replica_state_key)
  redis.call('PEXPIRE', tried_key, REPLICA_TTL_MS)
  redis.call('DEL', ranks_done_key)
  redis.call('ZADD', expiries_key, math.min(lease_expiry, deadline), replica)
  return {'OK', decision, source, assignment_id, tostring(math.min(ttl, deadline_ms)),
    tostring(attempt)}
end

-- No usable peer with a replica key. Sources without one still beat a cold
-- start, as they would without fan-out; that choice is stored like any other
-- so every rank makes it, but takes no slot.
local function no_usable_peer()
  -- Never replace a live publication merely because a reader excluded it.
  if KEYS[10] and #candidates > 0 then
    return {'WAIT', tostring(attempt)}
  end
  if existing_sources then
    return take('EXISTING', '', '')
  end
  local cold = tonumber(redis.call('HGET', cold_key, cold_field(pool, domain))) or 0
  if cold < max_cold then
    -- No slot or lease while waiting. Every rank sees the first poll's
    -- deadline, and a live publication above always bypasses this delay.
    local grace = tonumber(ARGV[13])
    if KEYS[10] and grace > 0 then
      local eligible = tonumber(redis.call('HGET', replica_state_key, 'cold_eligible_ms'))
      if not eligible then
        eligible = now + grace
        redis.call('HSET', replica_state_key, 'cold_eligible_ms', eligible)
        redis.call('PEXPIRE', replica_state_key, REPLICA_TTL_MS)
      end
      if now < eligible then
        return {'WAIT', tostring(attempt)}
      end
    end
    return take('COLD', pool, '')
  end
  return {'WAIT', tostring(attempt)}
end

if #candidates == 0 then
  return no_usable_peer()
end

-- Fast path: if every candidate's slots are taken, wait without looking at
-- each candidate. Only safe when some candidate is certainly usable: there are
-- more candidates than sources this replica avoids plus sources with reports,
-- so at least one candidate is in neither. Otherwise all of them might be
-- unusable, and the scan below decides whether to cold start instead.
local inflight = tonumber(redis.call('HGET', inflight_key,
  inflight_field(mx_source_id, domain, enforcement))) or 0
if #candidates * max_xfer - inflight <= 0
    and redis.call('SCARD', tried_key) + redis.call('HLEN', suspect_key) < #candidates then
  return {'WAIT', tostring(attempt)}
end

local any_usable = false

-- The least busy usable candidate with a free slot, among those in this
-- replica's domain or those outside it, and its domain.
local function least_busy(in_domain)
  local best, best_domain, best_load
  for _, candidate in ipairs(candidates) do
    local source, source_domain = candidate[1], candidate[2]
    if (source_domain == domain) == in_domain
        and usable(tried_key, suspect_key, source, now) then
      any_usable = true
      local load = tonumber(redis.call('HGET', xfer_key, source)) or 0
      if load < max_xfer and (best == nil or load < best_load) then
        best, best_domain, best_load = source, source_domain, load
        if load == 0 then
          break
        end
      end
    end
  end
  return best, best_domain
end

-- Prefer a peer in this replica's domain; fall back to the others, which the
-- service only passes for PREFERRED and which a REQUIRED replica never takes.
-- With no domain, every candidate matches and the first pass covers them all.
local best, best_domain = least_busy(true)
if not best and enforcement ~= 'REQUIRED' then
  best, best_domain = least_busy(false)
end
if best then
  return take('PULL', best, best_domain)
end
if any_usable then
  return {'WAIT', tostring(attempt)}
end
return no_usable_peer()
