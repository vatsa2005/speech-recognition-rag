# import time
import inspect
#
# import redis.asyncio as redis
#
#
#
# class TokenBucket:
#     def __init__(self, capacity: float, refill_rate: float):
#         """
#         capacity: Maximum burst size (e.g., 10 messages at once).
#         refill_rate: How many tokens regenerate per second (e.g., 5 msgs/sec).
#         """
#         self.capacity = capacity
#         self.tokens = capacity  # Start with a full bucket
#         self.refill_rate = refill_rate
#         self.last_refill = time.monotonic()
#
#     def consume(self, tokens_needed: int = 1) -> bool:
#         now = time.monotonic()
#
#         # 1. Calculate exactly how much time has passed since the last check
#         time_elapsed = now - self.last_refill
#
#         # 2. Add new tokens based on time passed, capped at max capacity
#         new_tokens = time_elapsed * self.refill_rate
#         self.tokens = min(self.capacity, self.tokens + new_tokens)
#         self.last_refill = now
#
#         # 3. Check if we have enough tokens to allow the action
#         if self.tokens >= tokens_needed:
#             self.tokens -= tokens_needed
#             return True  # Request Allowed
#         else:
#             return False  # Request Blocked (Rate Limited)
#
#
# # Global dictionary to map IP addresses (or client IDs) to their own bucket
# RATE_LIMITS = {}

import time
import inspect


class DistributedTokenBucket:
    def __init__(self, redis_client):
        self.redis = redis_client

        # 2. The Atomic Lua Script
        # This script runs entirely inside the Redis server memory.
        # It reads the tokens, calculates the time delta, updates the bucket,
        # and returns 1 (Allowed) or 0 (Blocked) atomically.
        self.lua_script = """
        local key = KEYS[1]
        local capacity = tonumber(ARGV[1])
        local refill_rate = tonumber(ARGV[2])
        local now = tonumber(ARGV[3])
        local requested = 1

        -- Get current bucket state
        local bucket = redis.call("HMGET", key, "tokens", "last_refill")
        local tokens = tonumber(bucket[1])
        local last_refill = tonumber(bucket[2])

        -- Initialize bucket if it doesn't exist
        if not tokens then
            tokens = capacity
            last_refill = now
        end

        -- Calculate how many tokens to add based on elapsed time
        local time_passed = math.max(0, now - last_refill)
        local new_tokens = time_passed * refill_rate
        tokens = math.min(capacity, tokens + new_tokens)

        -- Check if request is allowed
        if tokens >= requested then
            tokens = tokens - requested
            redis.call("HMSET", key, "tokens", tokens, "last_refill", now)
            -- Auto-delete bucket from Redis memory after it's fully refilled
            redis.call("EXPIRE", key, math.ceil(capacity / refill_rate))
            return 1
        else
            redis.call("HMSET", key, "tokens", tokens, "last_refill", now)
            return 0
        end
        """
        # Load the script into Redis once for fast execution
        self.script_sha = None

    async def consume(self, client_id: str, capacity: int, refill_rate: int) -> bool:
        if not self.script_sha:
            sha = self.redis.script_load(self.lua_script)
            if inspect.isawaitable(sha):
                sha = await sha
            self.script_sha = sha

        now = time.time()

        # 3. Execute the script in Redis
        result = self.redis.evalsha(
            self.script_sha,
            1,  # Number of keys
            client_id,  # KEYS[1]
            capacity,  # ARGV[1]
            refill_rate,  # ARGV[2]
            now,  # ARGV[3]
        )
        if inspect.isawaitable(result):
            result = await result
        return result == 1
