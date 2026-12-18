-- Renew exactly one rank of a committed CPU publication. No rank can
-- resurrect an expired generation by sending a delayed heartbeat.
local owner, assignment, generation, world = unpack(
  redis.call('HMGET', KEYS[1], 'owner', 'assignment', 'generation', 'world'))
local now, ttl = now_ms(), tonumber(ARGV[5])
local earliest = redis.call('ZRANGE', KEYS[2], 0, 0, 'WITHSCORES')
if owner ~= ARGV[1] or assignment ~= ARGV[2] or generation ~= ARGV[3]
    or tonumber(ARGV[4]) >= tonumber(world)
    or not earliest[2] or tonumber(earliest[2]) <= now then
  return {'STALE'}
end
redis.call('ZADD', KEYS[2], 'XX', now + ttl, ARGV[4])
redis.call('PEXPIRE', KEYS[1], ttl)
redis.call('PEXPIRE', KEYS[2], ttl)
return {'OK'}
