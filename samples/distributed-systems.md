# Distributed Systems Study Notes

## Retries and idempotency

Networks fail in two different ways that look identical to a client: the request may never reach the server, or the server may finish the work and the response may be lost on the way back. A client that simply retries after a timeout cannot tell these cases apart. For reads this is harmless, but for payments a blind retry can charge a customer twice.

An idempotency key solves this. The client generates a unique key for each logical operation and sends it with every attempt. The server records the key together with the outcome of the first successful attempt. When a retry arrives with the same key, the server returns the stored outcome instead of executing the operation again. Keys usually live in a fast store such as Redis with a time-to-live of a day or more, long enough to outlast any realistic retry window.

Two attempts with the same key can arrive concurrently. To handle that, the server first writes the key with a pending marker using an atomic set-if-not-exists operation. A second attempt that finds the key still pending receives a conflict response and backs off. Without this lock both attempts could pass the check and execute.

Retries themselves should use exponential backoff: wait 100 milliseconds, then 200, then 400, and so on, up to a cap. Adding random jitter to each delay prevents thousands of clients from retrying in lockstep after an outage, a failure pattern called a retry storm or thundering herd. Clients should also stop after a bounded number of attempts and surface the failure.

## Consistency and replication

A single database server is a single point of failure, so production systems replicate data across machines. Replication introduces a choice between consistency and availability when the network partitions. The CAP theorem states that during a partition a system must either reject some requests to stay consistent or serve possibly stale data to stay available.

Leader-based replication sends every write to one leader, which forwards a log of changes to followers. Synchronous replication waits for followers before acknowledging a write, trading latency for durability. Asynchronous replication acknowledges immediately, so a leader crash can lose the most recent writes.

## Consensus with Raft

Raft is a consensus algorithm designed to be understandable. Nodes are leaders, followers or candidates. A leader sends periodic heartbeats; if a follower hears nothing before its election timeout, it becomes a candidate and requests votes. Election timeouts are randomized, typically between 150 and 300 milliseconds, so that two nodes rarely start elections at the same moment and split the vote.

A log entry is committed once a majority of nodes have stored it. Because any two majorities overlap, a newly elected leader is guaranteed to have every committed entry. A five-node cluster therefore tolerates two failures, while a four-node cluster still tolerates only one, which is why clusters use odd sizes.

## Caching

Caches cut latency and load but introduce staleness. Cache-aside is the most common pattern: the application checks the cache, falls back to the database on a miss, and writes the result into the cache. Every entry needs an expiry or an explicit invalidation path. When a popular key expires, many requests can miss at once and overwhelm the database; request coalescing or early probabilistic refresh avoids this cache stampede.

## Message queues

Queues decouple producers from consumers and absorb traffic spikes. Most brokers, including Kafka and SQS, deliver messages at least once, so consumers must be idempotent: processing the same message twice must have the same effect as processing it once. A dead-letter queue collects messages that repeatedly fail so they can be inspected instead of blocking the stream. Kafka preserves order only within a partition, so messages that must stay ordered need the same partition key.
