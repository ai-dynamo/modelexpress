-- Record one rank's outcome. When every rank has reported SUCCESS, the slot is
-- returned and the replica's state is dropped; it becomes a peer once its
-- ranks publish READY in the P2P registry. A failure returns the slot and
-- keeps the replica's attempt count and tried set for its next acquire.
--
-- KEYS[1]: replica:<r> state hash
-- KEYS[2]: tried:<r> set
-- KEYS[3]: ranks_done:<r> set
-- KEYS[4]: xfer_n hash
-- KEYS[5]: inflight hash
-- KEYS[6]: cold hash
-- KEYS[7]: suspect hash
-- KEYS[8]: expiries zset
-- Checkpoint mode only: KEYS[9..10] snapshot and per-rank heartbeats,
-- ARGV[6..9] publication, generation, source heartbeat TTL and part count.
-- ARGV[1]: replica_key
-- ARGV[2]: mx_source_id
-- ARGV[3]: assignment_id
-- ARGV[4]: worker rank
-- ARGV[5]: outcome (SUCCESS, FAILED_SOURCE or FAILED_LOCAL)
--
-- Returns {'OK'}, {'STALE'} when the assignment is no longer current or has
-- expired, {'MISMATCH'}, or {'BAD_ARGS', which} when an argument is malformed.

local bad = bad_int_arg({{4, 0}})
if bad then
  return {'BAD_ARGS', bad}
end
if not (ARGV[5] == 'SUCCESS' or ARGV[5] == 'FAILED_SOURCE' or ARGV[5] == 'FAILED_LOCAL') then
  return {'BAD_ARGS', 'ARGV[5]'}
end

local replica_state_key, tried_key, ranks_done_key = KEYS[1], KEYS[2], KEYS[3]
local xfer_key, inflight_key, cold_key = KEYS[4], KEYS[5], KEYS[6]
local suspect_key, expiries_key = KEYS[7], KEYS[8]
local replica, mx_source_id, outcome = ARGV[1], ARGV[2], ARGV[5]
local rank = tonumber(ARGV[4])

local stored_id, stored_world, stored_assignment_id, decision, source, lease_expiry,
    deadline = unpack(redis.call('HMGET', replica_state_key, 'mx_source_id', 'world',
  'assignment_id', 'decision', 'source', 'lease_expiry', 'deadline'))
if stored_assignment_id ~= ARGV[3] then
  return {'STALE'}
end
local world = tonumber(stored_world)
if stored_id ~= mx_source_id or rank >= world then
  return {'MISMATCH'}
end

-- An expired assignment is revoked here, as acquire would, and the outcome is
-- dropped, so it does not matter which of the two runs first.
local now = now_ms()
if tonumber(lease_expiry) <= now or tonumber(deadline) <= now then
  free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key, expiries_key,
    replica)
  return {'STALE'}
end

if outcome == 'SUCCESS' then
  if KEYS[9] then
    if decision == 'COLD' then
      local pending = redis.call('HGET', replica_state_key, 'pending_snapshot')
      if ARGV[6] == '' or tonumber(ARGV[9]) ~= world or (pending and pending ~= ARGV[6]) then
        return {'MISMATCH'}
      end
      redis.call('HSET', replica_state_key, 'pending_snapshot', ARGV[6])
    elseif ARGV[6] ~= '' then
      return {'MISMATCH'}
    else
      local earliest = redis.call('ZRANGE', KEYS[10], 0, 0, 'WITHSCORES')
      if not earliest[2] or tonumber(earliest[2]) <= now
          or redis.call('HGET', KEYS[9], 'owner') ~= source
          or redis.call('HGET', KEYS[9], 'publication')
            ~= redis.call('HGET', replica_state_key, 'pinned_snapshot') then
        free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key,
          expiries_key, replica)
        return {'STALE'}
      end
    end
  end
  redis.call('SADD', ranks_done_key, rank)
  if redis.call('SCARD', ranks_done_key) < world then
    redis.call('PEXPIRE', ranks_done_key, REPLICA_TTL_MS)
    return {'OK'}
  end
  if KEYS[9] and decision == 'COLD' then
    local ttl = tonumber(ARGV[8])
    redis.call('HSET', KEYS[9], 'owner', replica, 'assignment', ARGV[3],
      'publication', ARGV[6], 'generation', ARGV[7], 'world', world)
    redis.call('DEL', KEYS[10])
    for r = 0, world - 1 do
      redis.call('ZADD', KEYS[10], now + ttl, r)
    end
    redis.call('PEXPIRE', KEYS[9], ttl)
    redis.call('PEXPIRE', KEYS[10], ttl)
  end
  -- The source just served a full pull, and this replica is newly loaded:
  -- reports about either no longer apply.
  if decision == 'PULL' then
    redis.call('HDEL', suspect_key, source)
  end
  redis.call('HDEL', suspect_key, replica)
  free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key, expiries_key,
    replica)
  redis.call('DEL', replica_state_key, tried_key)
  return {'OK'}
end

if outcome == 'FAILED_SOURCE' and decision == 'PULL' then
  redis.call('SADD', tried_key, source)
  redis.call('PEXPIRE', tried_key, REPLICA_TTL_MS)
  add_report(suspect_key, source, replica, now)
end
free_slot(replica_state_key, ranks_done_key, xfer_key, inflight_key, cold_key, expiries_key,
  replica)
return {'OK'}
