-- Extend the lease of the replica's current assignment. The deadline is not
-- extended, so the assignment's expiry moves forward only until it reaches the
-- deadline, and a renew never shortens the lease. The ranks_done and tried
-- sets' ttl is refreshed too, so a long load does not lose them.
--
-- KEYS[1]: replica:<r> state hash
-- KEYS[2]: tried:<r> set
-- KEYS[3]: ranks_done:<r> set
-- KEYS[4]: expiries zset
-- ARGV[1]: replica_key
-- ARGV[2]: mx_source_id
-- ARGV[3]: assignment_id
-- ARGV[4]: worker rank
-- ARGV[5]: lease ttl ms
--
-- Returns {'OK', ttl_ms} with the time left, which the deadline can make
-- shorter than the lease ttl, {'STALE'} when the assignment is no longer
-- current or has expired, {'MISMATCH'}, or {'BAD_ARGS', which} when an
-- argument is malformed.

local bad = bad_int_arg({{4, 0}, {5, 1}})
if bad then
  return {'BAD_ARGS', bad}
end

local replica_state_key, expiries_key = KEYS[1], KEYS[4]
local replica, mx_source_id, assignment_id = ARGV[1], ARGV[2], ARGV[3]
local rank, ttl = tonumber(ARGV[4]), tonumber(ARGV[5])

local stored_id, stored_world, stored_assignment_id, stored_lease_expiry, stored_deadline =
  unpack(redis.call('HMGET', replica_state_key, 'mx_source_id', 'world', 'assignment_id',
    'lease_expiry', 'deadline'))
if stored_assignment_id ~= assignment_id then
  return {'STALE'}
end
if stored_id ~= mx_source_id or rank >= tonumber(stored_world) then
  return {'MISMATCH'}
end

-- An expired assignment stays until acquire or a sweep revokes it; renewing
-- must not bring it back.
local now = now_ms()
local deadline = tonumber(stored_deadline)
if tonumber(stored_lease_expiry) <= now or deadline <= now then
  return {'STALE'}
end
local lease_expiry = math.max(tonumber(stored_lease_expiry), now + ttl)
local expiry = math.min(lease_expiry, deadline)
redis.call('HSET', replica_state_key, 'lease_expiry', lease_expiry)
redis.call('ZADD', expiries_key, 'XX', expiry, replica)
for i = 2, 3 do
  redis.call('PEXPIRE', KEYS[i], REPLICA_TTL_MS)
end
return {'OK', tostring(expiry - now)}
