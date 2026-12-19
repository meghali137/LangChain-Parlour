from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()

model1 = ChatGroq(model="openai/gpt-oss-20b")
model2 = ChatGroq(model="openai/gpt-oss-120b")

prompt1 = PromptTemplate(
    template= 'Generate short and simple notes from the following text, \n {text}',
    input_variables = ['text']
)


prompt2 = PromptTemplate(
    template= 'Generate 5 short one line question-answers quiz from the following text, \n {text}',
    input_variables = ['text']
)

prompt3 = PromptTemplate(
    template= 'Merge the provided notes and quiz into a single document \n notes {notes} and \n quiz {quiz}',
    input_variables = ['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes' : prompt1 | model1 | parser,
    'quiz' : prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser
chain = parallel_chain | merge_chain

text = """Systems Architecture & Distributed Systems Reference
1. Networking Basics: HTTP, DNS, TCP, REST vs. gRPC
At the transport layer, TCP provides reliable, ordered, congestion-controlled byte streams between hosts via a three-way handshake, retransmissions, and flow control. Before a client can open a TCP connection to a hostname, DNS resolves human-readable domain names into IP addresses through hierarchical lookups (recursive resolvers, root, TLD, authoritative servers) governed by TTL caching.

On top of TCP (and commonly TLS), HTTP defines request/response semantics, status codes, headers, and caching directives. REST builds on HTTP resources and verbs (GET, POST, PUT, PATCH, DELETE), favoring human readability, statelessness, and broad browser/proxy compatibility—often using JSON payloads. gRPC, by contrast, uses HTTP/2 multiplexing, strongly typed Protocol Buffers (Protobuf) schemas, bidirectional streaming, and compact binary framing, making it well-suited for low-latency internal microservice-to-microservice calls.

2. Databases: SQL vs. NoSQL, Indexing, Replication, Sharding
SQL (relational) databases enforce schemas, ACID transactions, foreign-key integrity, and relational joins, excelling at complex queries and financial consistency. NoSQL databases (document, key-value, wide-column, graph) trade rigid relational joins for flexible schemas, horizontal scale-out, or specialized access patterns.

Indexing (such as B-trees for range/equality lookups or inverted/GIN structures for specialized fields) accelerates reads at the cost of extra storage and slower writes. Replication copies data across nodes—typically primary-replica (asynchronous or semi-synchronous) for read scaling and failover, or multi-leader/Raft-backed groups for higher write availability. Sharding (horizontal partitioning) splits a dataset across independent shards using a partition key (hash or range) to overcome single-node storage and write limits, introducing challenges around cross-shard joins, rebalancing, and hot keys.

3. Caching: Redis, CDN, Cache Invalidation
Caching reduces latency and shields origin databases by keeping hot data closer to the caller. CDNs cache static assets—and increasingly edge-computed or short-TTL dynamic responses—at geographically distributed Points of Presence (PoPs) to cut round-trip time. Redis acts as a fast in-memory data store (supporting strings, hashes, sorted sets, locks, and pub/sub) for session state, rate-limit counters, leaderboards, and look-aside/write-through application caches.

The hardest part of caching is cache invalidation: keeping cached copies aligned with source-of-truth writes. Common strategies include TTL expiration (accepting bounded staleness), explicit delete-on-write (cache-aside), write-through/write-behind pipelines, and versioned keys. Stampedes or "thundering herds" on hot-key expiry are mitigated with request coalescing/single-flight locks, jittered TTLs, or probabilistic early refresh.

4. Scaling: Load Balancers, Horizontal vs. Vertical Scaling
Vertical scaling increases capacity on a single machine (more CPU, RAM, NVMe), which is operationally simple up to hardware ceilings and single-point-of-failure limits. Horizontal scaling adds more instances behind a load balancer (L4 transport-level or L7 application-aware), enabling elastic capacity and rolling deployments.

Load balancers distribute traffic via round-robin, least connections, consistent hashing (useful for session affinity or cache routing), and health checks. True horizontal scale requires pushing mutable state out of app servers into databases, caches, or object stores so any healthy replica can serve any request.

5. Distributed Systems Theory: CAP Theorem, Consistency Models, Consensus
The CAP theorem states that during a network partition (P), a distributed data store must choose between returning a consistent, up-to-date response (C) or remaining available to answer every request (A). In practice, partitions are rare compared to tail latency, so engineers also reason in terms of PACELC (under partition: A vs. C; else: latency vs. consistency).

Consistency models specify observable guarantees across replicas:

Strong / Linearizable: Reads reflect the latest committed write as if there were a single copy.

Sequential: All nodes observe writes in the same order, though not necessarily real-time order.

Causal: Causally related operations appear in order; concurrent ones may diverge.

Eventual: Replicas converge once updates stop arriving, allowing temporary staleness.

Consensus protocols (such as Paxos and Raft) allow a group of nodes to agree on a single ordered log of state transitions despite minority node crashes, forming the backbone of replicated metadata stores, leader election, and strongly consistent clusters.

6. Async Systems: Message Queues (Kafka, RabbitMQ), Event-Driven Design
Synchronous request chains couple caller and callee availability and amplify tail latency. Event-driven design decouples producers from consumers by emitting immutable facts (events) that downstream services process independently.

RabbitMQ excels as a traditional message broker with rich routing (exchanges, bindings, priority/DLQ semantics) and per-message acknowledgment for task queues and competing consumers. Apache Kafka is built as a partitioned, append-only distributed commit log with consumer groups and retention windows, making it ideal for high-throughput event streaming, replayability, and stream processing. Because networks can duplicate deliveries, consumers should be idempotent (using deduplication keys or upserts) and coordinate DB writes with event emission via patterns like the transactional outbox.

7. Reliability: Rate Limiting, Retries, Monitoring, Fault Tolerance
Resilient services assume dependencies will degrade. Rate limiting (token bucket, leaky bucket, sliding window) protects shared capacity from abuse, noisy neighbors, and retry storms. Retries should be bounded, target transient failures only, and use exponential backoff with jitter alongside idempotency keys so retries do not double-charge or corrupt state.

Fault tolerance contains blast radiuses through timeouts, circuit breakers (failing fast when error rates spike), bulkheads/isolation, graceful degradation, and multi-AZ/region redundancy. Finally, monitoring and observability—metrics (latency percentiles like p95/p99, traffic, errors, saturation), structured logs, and distributed tracing—turn symptoms into actionable alerts, SLOs, and root-cause diagnostics."""

result = chain.invoke({'text' : text})
print(result)
print(chain.get_graph().print_ascii())