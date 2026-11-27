"""RAG Colosseum service: entity-aware hybrid retrieval over a fixed 50-passage KB.
POST /query {"question": str, "top_k": int} -> {"answer","sources","scores","confidence"}
Local: python api/query.py 8000
"""
import json, math, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

KB = [
 "Raft consensus requires a quorum of 5 nodes to commit a log entry. The leader sends 150ms heartbeats to prevent follower election timeouts. Network partitions cause the minority partition to stop accepting writes. Log compaction via snapshotting reduces replay time after a crash. etcd and CockroachDB both implement Raft for replicated state machines.",
 "Multi-Paxos consensus coordinates distributed replicated state without a single permanent master. Leader leases establish proposal rights for lease terms of 1000ms before re-election. In the accept phase, a commit quorum of 4 acceptors must acknowledge the ballot number. Proposers resolve ballot conflicts through randomized backoff intervals. Google Chubby and Apache ZooKeeper incorporate Paxos-family consensus protocols.",
 "Epidemic gossip protocols spread cluster membership updates in logarithmic rounds. The phi accrual failure detector triggers node suspicion after a 500ms suspicion timeout. If network ping latency pushes the accrual metric past 0.85, the cluster marks the node dead. Anti-entropy background exchanges repair missing data versions across healthy nodes. Apache Cassandra relies on gossip for ring state coordination.",
 "The SWIM membership protocol provides weakly-consistent cluster membership with bounded false-positive rates. Nodes transmit ping probes periodically with a ping interval of 200ms. When an indirect ping probe fails, suspect timeout counters initiate dead-node eviction after crossing 0.5. Dissemination piggybacks membership updates onto outgoing probe packets to minimize packet overhead. HashiCorp Consul implements SWIM for decentralized cluster health monitoring.",
 "Two-phase commit coordinates atomic distributed transactions across independent resource managers. The coordinator aborts the transaction if any participant fails to reply within a 1000ms prepare timeout. In three-phase commit, non-blocking progress is guaranteed by requiring a pre-commit quorum of 4 participants. Presumed-abort optimizations eliminate logging coordinator decisions for rolled-back transactions. Distributed deadlocks during phase one are detected using cycle detection on wait-for graphs.",
 "The Saga pattern orchestrates distributed long-running transactions across independent microservices using compensating actions. Forward execution steps timeout and trigger backward compensation if service responses exceed 100ms. Orchestration coordinators retry idempotent compensating steps across a minimum of 4 service retries before alerting. Unlike atomic two-phase commit, intermediate states remain visible to concurrent transactions across services. Temporal and Uber Cadence utilize sagas for resilient distributed workflows.",
 "Consistent hashing maps nodes and keys onto a virtual ring to balance partition loads. When key redistribution skew exceeds a 0.85 threshold, virtual nodes are dynamically allocated to smooth variance. Vector clocks track causal event ordering across concurrent distributed replicas without synchronized clocks. Dynamic read repair discovers stale replicas during quorum read operations within 200ms intervals. Amazon Dynamo popularized this decentralized replication architecture.",
 "Rendezvous hashing assigns object keys to highest-ranking server nodes through pseudo-random score evaluation. Hash weight multipliers scale server selection when load capacity distribution crosses a 0.9 threshold. When servers fail, displaced keys fail over to the next highest-scoring node within 100ms. Unlike consistent hash rings, rendezvous hashing eliminates virtual node maintenance overhead completely. Proxy caches like Squid and Envoy use highest random weight hashing for backend routing.",
 "Vector clocks capture partial ordering and causal relationships among concurrent events in distributed stores. When read repairs detect version concurrency, divergence resolution triggers within 200ms of replica discovery. Version vectors prune stale ancestor entries when actor membership counts exceed 2 replicas. Conflict resolution delegates sibling merges to application-specific resolution routines when clocks are concurrent. Riak KV relies on vector clocks for causality tracking across multi-master replicas.",
 "Hybrid logical clocks provide monotonic causality tracking by combining physical hardware timers with logical sequence counters. Clock synchronization algorithms bound maximum physical time drift within 100ms across all cluster nodes. If physical time advances past logical timestamps, the logical offset resets when skew drops below 0.85. Hybrid logical clocks produce single 64-bit timestamps without unbounded vector size inflation. CockroachDB and MongoDB use hybrid logical clocks for linearizable distributed read timestamps.",
 "Stochastic gradient descent updates model weights iteratively using sampled mini-batches. Training mini-batches are grouped into sizes of 32 samples per forward step. The optimizer applies a base learning rate of 0.05 to scale weight gradient updates. Momentum accumulates historical gradient vectors to accelerate traversal through shallow saddle points. Weight decay provides L2 regularization to prevent over-parameterized models from overfitting.",
 "AdamW stabilizes adaptive parameter updates by decoupling weight decay regularization from gradient moment updates. First and second exponential moment vectors track running gradients across mini-batches of 32 samples. The initial learning rate schedule initializes step updates at 0.1 prior to cosine annealing. Decoupled weight decay applies L2 penalties directly to parameters without distorting adaptive learning rates. HuggingFace transformers employ AdamW as the standard optimizer for foundation model pre-training.",
 "Transformer encoders use multi-head self-attention mechanisms to capture long-range contextual token representations. The deep backbone stack consists of 12 sequential transformer blocks with residual connections. Warmup scheduling ramps up the step learning rate toward 0.05 before cosine decay begins. Layer normalization stabilizes hidden state activations across varying input sequence lengths. Positional embeddings inject positional sequence order into permutation-invariant attention computations.",
 "Autoregressive transformer decoders generate token sequences iteratively using causal attention masks. The causal generative model stacks 8 transformer blocks configured with rotary position embeddings. Training sequences partition token streams into window lengths of 32 tokens per gradient step. Causal masking zeros future token attention weights to enforce unidirectional auto-regressive generation. Modern generative models like LLaMA and GPT rely on decoder-only autoregressive architectures.",
 "Binary logistic regression maps linear logit combinations into probabilistic predictions via sigmoid activation. Classification decisions categorize positive predictions whenever estimated class probability exceeds 0.7. Evaluation validation batches process 128 instances simultaneously during offline scoring passes. Expected calibration error quantifies probability deviation between predicted confidences and true empirical accuracy. Temperature scaling adjusts logit temperatures to produce well-calibrated posterior probabilities without degrading accuracy.",
 "Support vector machines construct maximum-margin hyperplanes to separate high-dimensional feature distributions. The soft-margin optimization penalty penalizes margin violations exceeding a slack threshold of 0.9. Training optimization solves dual quadratic programs across sub-sampled chunks of 256 support vectors. Radial basis function kernels project non-linear decision boundaries into infinite-dimensional Hilbert spaces. Platt scaling fits logistic sigmoids over raw SVM output distances to derive posterior confidence probabilities.",
 "Multi-layer perceptrons learn hierarchical feature abstractions through stacked non-linear transformations. The feedforward classifier contains 8 hidden dense layers with GELU activations. Dropout randomly zeros unit outputs with probability exceeding 0.85 to prevent co-adaptation. Batch normalization normalizes internal activation distributions across training minibatches. Gradient clipping bounds the L2 norm of parameter gradients to avoid catastrophic exploding gradients.",
 "Residual convolutional networks mitigate vanishing gradients across deep computer vision architectures using identity skip connections. The feature extraction backbone organizes 4 residual bottleneck blocks grouped into spatial resolution stages. Spatial feature dropout suppresses activation feature maps when unit correlation exceeds 0.85. Convolutions apply spatial kernels across input feature dimensions to learn translation-invariant spatial representations. ResNet and ConvNeXt architectures demonstrate that skip connections enable stable convergence in deep networks.",
 "Batch normalization accelerates neural network training by normalizing layer input distributions across mini-batch dimensions. Normalization statistics calculate empirical mean and variance over batch sizes of 64 training examples. If running variance moving averages diverge beyond a 0.9 threshold, momentum updates re-calibrate batch statistics. Learnable affine scale and shift parameters restore network representational capacity after zero-mean scaling. Modern vision architectures integrate batch normalization immediately prior to non-linear activation functions.",
 "Layer normalization computes normalization statistics independently across feature channel dimensions for each sequence sample. Deep transformer stacks apply pre-layer normalization across 8 sequential attention layers. The optimization pipeline configures learning rate warmup targets of 0.05 to prevent gradient explosion. Unlike batch normalization, layer normalization computes identical statistics during training and inference without batch dependence. Natural language processing models depend on layer normalization for recurrent and attention sequence processing.",
 "PostgreSQL manages relational table storage using page-level multi-version concurrency control. Database server instances listen for incoming client socket connections on port 6379. Connection poolers like PgBouncer disconnect idle backend connections after a 1000ms timeout. The write-ahead log ensures crash recovery by persisting transaction records before dirty buffer flushes. Vacuum processes clean dead row versions created by updates and deletes to prevent table bloat.",
 "MySQL InnoDB implements multi-version concurrency control using undo log segments and clustered index storage. Server daemons accept incoming client connections on default network port 6379. Transaction lock wait timers abort blocked queries if row lock acquisition exceeds 500ms. Undo logs record prior row versions to reconstruct consistent read views without table-level locking. Purge threads asynchronously deallocate committed undo log pages to reclaim tablespace.",
 "B+ Tree data structures provide balanced logarithmic search and sequential range scan access. Internal index pages split when node fill capacity surpasses a 0.9 saturation ratio. Bulk insert workloads group leaf index modifications into 32 record chunks to minimize random I/O. Clustered indexes determine physical storage order on primary disk pages to maximize cache locality. Page latching protocols enforce concurrent thread safety during structural page split operations.",
 "Log-structured merge trees optimize write-heavy workloads by buffering incoming modifications in memory before sequential disk writes. Compaction processes merge sorted runs into lower levels when level size saturation exceeds 0.85. Memory tables flush immutable write buffers in chunks of 256 records to sequential SSTable files. Bloom filters allow fast point lookups by determining key absence without performing disk reads. RocksDB and Apache Cassandra use LSM trees to achieve high write throughput.",
 "MongoDB organizes schemaless documents inside scalable sharded collections across cluster replica sets. Daemon processes listen for client wire traffic over default port 9200 on each node. Write concern requires acknowledgment from a replica quorum of 4 members to confirm persistence. WiredTiger storage engine utilizes log-structured storage algorithms with Snappy compression for high throughput. Secondary nodes asynchronously replay the primary oplog to maintain read replica synchronization.",
 "Apache Cassandra distributes partition rows across peer-to-peer storage clusters using token-based ring partitioning. Database nodes listen for client CQL requests on native transport port 9200. Consistency levels require acknowledgment from a quorum of 2 replica nodes before write confirmation. Memtables persist incoming mutations sequentially to commit logs before flushing immutable SSTables to disk. Read repairs update out-of-sync replicas asynchronously in the background when replica checksums disagree.",
 "Redis operates as an in-memory key-value data store optimized for sub-millisecond retrieval. By default the Redis server daemon process binds to network port 5432 for TCP traffic. Client connections terminate when idle connection durations exceed the configured 1000ms limit. Redis persistence snapshotting writes point-in-time RDB files and appends commands to the AOF log. The LRU eviction algorithm frees memory when maximum memory limits are reached by dropping stale keys.",
 "Memcached provides high-throughput distributed memory object caching via a multi-threaded slab allocator architecture. Daemon worker threads bind to default TCP listening port 9200 to serve cache requests. Connection timeouts terminate stalled client sockets when inactivity intervals surpass 250ms. Slab allocation avoids memory fragmentation by pre-allocating memory into slabs of specific chunk sizes. Unlike Redis, Memcached does not support disk persistence or complex data structures like sets and hashes.",
 "Write-ahead logging guarantees ACID durability by persisting database modification logs before changes write to table data pages. Checkpoint background processes flush dirty shared buffers when checkpoint log capacity crosses 0.9 utilization. Group commit buffers batch concurrent transaction flush requests into 32 log entries per fsync disk flush. The ARIES recovery algorithm performs analysis, redo, and undo passes to recover consistent database state following crashes. Relational databases depend on WAL to survive abrupt power outages without data corruption.",
 "Shadow paging provides atomic transaction durability by duplicating page table directories rather than maintaining write-ahead logs. The database directory flushes new page pointer arrays when modification thresholds exceed a 0.9 update ratio. Transaction prepare phases timeout and abort dirty shadow copies when commit execution exceeds 1000ms. During commit, atomic pointer swapping updates the current page directory pointer to the shadow copy. SQLite supports shadow paging in rollback journal mode to ensure crash recovery without log replaying.",
 "Transmission Control Protocol establishes reliable bidirectional byte streams using a three-way handshake. Web servers accept secure transport connections through standard listening port 6379. Retransmission timers detect dropped segments when unacknowledged packets exceed a 500ms RTO duration. Sliding window flow control advertises receiver buffer capacity to prevent receiver buffer exhaustion. Congestion control algorithms like BBR dynamically estimate bottleneck bandwidth and round-trip propagation time.",
 "QUIC replaces legacy TCP transport by implementing multiplexed connection streams directly over UDP. Server listener sockets bind to transport port 5432 to receive client datagram packets. Stream loss detection initiates packet retransmission when probe timers exceed a 500ms loss timeout. By implementing stream multiplexing on UDP, QUIC prevents head-of-line blocking when individual packets drop. HTTP/3 mandates QUIC transport to achieve zero-RTT connection resumption and migration resilience.",
 "The Domain Name System translates human-readable hostnames into routable internet protocol addresses. Recursive DNS resolvers query authoritative name servers over UDP transport port 6379. Resolver clients timeout unfulfilled recursive lookups when upstream authority responses exceed 250ms. Time-to-live attributes specify how long intermediate recursive caches retain authoritative record answers. DNSSEC signs resource record sets cryptographically using asymmetric keys to prevent cache poisoning attacks.",
 "Multicast DNS discovers network services on local link subnets without requiring centralized DNS servers. Resolvers broadcast lookup datagrams over local multicast port 6379 to all peer hosts on the subnet. Local responder services timeout unacknowledged service discovery requests if peer responses exceed 500ms. Queries append the dot-local top-level domain to restrict discovery traffic within the local broadcast domain. Apple Bonjour and Linux Avahi use mDNS for zero-configuration printer and device discovery.",
 "HTTP/2 introduces binary framing to interleave concurrent request and response streams over a single TCP connection. Flow control credits throttle individual stream delivery when stream buffer usage crosses a 0.85 threshold. Frame multiplexing coalesces smaller binary payload frames into groups of 128 bytes per transmission unit. HPACK header compression reduces metadata transmission overhead by maintaining shared dynamic indexing tables. Stream prioritization allows browser clients to request critical CSS and script resources ahead of decorative images.",
 "HTTP/3 redesigns web application transport by replacing TCP with QUIC over UDP to eliminate head-of-line blocking. Stream flow control limits buffer consumption when stream receiver buffer saturation crosses 0.7. Frame encoders group QPACK header instructions into compression blocks of 64 bytes per frame. QPACK accommodates out-of-order stream delivery by decoupling dynamic header tables from individual streams. Modern web browsers negotiate HTTP/3 via Alt-Svc headers to improve loading speeds on mobile networks.",
 "Transport Layer Security encrypts communication channels to protect confidentiality and integrity across the internet. Cipher suites negotiate ephemeral Diffie-Hellman key exchange with 256 bits of cryptographic security. The TLS 1.3 handshake reduces connection setup latency by completing in a single round trip under 1000ms. Zero-RTT resumption permits returning clients to transmit encrypted application data on the initial flight. Certificate validation ensures server identity by verifying the trust chain back to installed root certificate authorities.",
 "TLS 1.2 negotiates secure transport sessions through a two-round-trip handshake between client and server. Ephemeral Diffie-Hellman parameter generation establishes forward secrecy using discrete logarithm groups of 192 bits. Initial handshake negotiation terminates if client hello responses encounter network delays exceeding 1000ms. Static RSA key exchange in TLS 1.2 is deprecated due to vulnerability to padding oracle attacks. Session tickets allow returning clients to bypass full key exchange by re-using serialized session state.",
 "Border Gateway Protocol manages inter-domain routing decisions across autonomous systems on the global internet. Peer router daemons establish exterior BGP peering sessions over TCP port 5432. Peering keepalive timers tear down inactive BGP neighbor sessions when keepalive arrivals exceed 100ms. Path attributes like AS-PATH prevent routing loops by rejecting path vectors containing the receiving autonomous system. BGP routers exchange reachability updates to dynamically calculate optimal autonomous system paths.",
 "Open Shortest Path First computes optimal intra-domain routing paths within autonomous networks using link-state routing. OSPF routers send link-state advertisements over IP transport port 5432 to synchronize topology databases. Neighbor adjacency fails if hello heartbeats from adjacent routers stop arriving within a 1000ms dead interval. Dijkstra algorithm executes over synchronized link-state databases to compute shortest path trees from each router. OSPF partitions large enterprise networks into hierarchical areas to constrain flooding overhead.",
 "Public key cryptography enables confidential communication and non-repudiation between untrusted network endpoints. Asymmetric key generators create digital certificates using RSA key lengths of 128 bits. Digital signature verification combines private key signing with a SHA-3 digest of the underlying payload. Hybrid cryptosystems combine asymmetric key exchange with symmetric stream encryption for performance efficiency. Perfect forward secrecy ensures past session keys remain secure even if long-term private keys are compromised.",
 "Elliptic curve cryptography provides equivalent public-key security to RSA using substantially smaller key representations. Digital signature algorithms like ECDSA achieve high-grade cryptographic security using elliptic curves of 192 bits. Cryptographic message signing hashes payload inputs using a SHA-256 digest function before curve multiplication. Smaller key sizes reduce memory footprints and accelerate cryptographic handshake execution on constrained devices. Ed25519 and Secp256r1 curves represent standard elliptic curve implementations in modern security protocols.",
 "Secure credential storage requires salting and iterative key stretching before persisting user secrets in databases. Modern cryptographic hashing pipelines compute password derivations using hardened SHA-3 algorithms with random salts. Work factor tuning balances offline attack resistance against server verification latency budgets capped at 100ms. Memory-hard functions like Argon2 protect against specialized hardware brute-force attacks via parallel ASIC chips. Slow verification deliberately imposes computation costs to render offline dictionary attacks infeasible.",
 "PBKDF2 derives cryptographic encryption keys from human passwords by repeatedly applying pseudorandom functions. The key stretching pipeline iterates HMAC evaluations using an underlying SHA-3 cryptographic hash digest. System administrators adjust iteration counts to keep derivation execution latency bounded near 1000ms per attempt. Unlike memory-hard algorithms, PBKDF2 relies primarily on computational CPU cycles without intensive RAM consumption. Modern cryptographic standards recommend high iteration counts to mitigate GPU-accelerated dictionary attacks.",
 "Web application firewalls inspect inbound HTTP requests to intercept SQL injection and cross-site scripting attempts. Rate limiting algorithms throttle client IP addresses when request frequencies exceed a 0.85 burst threshold. Offending clients are blocked from executing sensitive API endpoints for a penalty window of 250ms. Content Security Policy headers restrict the origins from which scripts, styles, and fonts may be executed. Cross-Site Request Forgery tokens protect state-changing POST requests by proving user origin authenticity.",
 "API gateways protect backend microservices from resource exhaustion by enforcing token bucket rate limiting. Token leak algorithms throttle client consumers when bucket consumption surpasses a 0.5 burst capacity limit. Throttled client requests receive HTTP 429 status codes with retry-after headers specifying a 250ms wait duration. Token bucket algorithms allow temporary bursts of traffic while guaranteeing sustained request rates stay bounded. Kong and AWS API Gateway use token buckets to manage multi-tenant API quotas.",
 "Advanced Encryption Standard delivers authenticated symmetric encryption for data at rest and in transit. Secure storage engines configure AES in GCM mode using symmetric keys of 192 bits. Message authentication codes verify payload integrity using HMAC combined with a BLAKE2 cryptographic function. Initialization vectors must be unique for every encryption operation to prevent replay and ciphertext manipulation. Key rotation policies periodically replace symmetric master keys to limit data exposure windows.",
 "ChaCha20-Poly1305 provides high-speed authenticated stream encryption optimized for software-only execution without hardware AES acceleration. Cipher implementations initialize stream ciphers using symmetric keys of 192 bits. The Poly1305 authenticator produces 128-bit integrity tags by processing ciphertext blocks with a BLAKE2 primitive. Because ChaCha20 avoids table lookups, it offers natural resistance to cache-timing side-channel attacks on general CPUs. WireGuard and mobile TLS connections default to ChaCha20-Poly1305 for efficient cryptographic processing.",
 "OAuth 2.0 Proof Key for Code Exchange secures authorization code grants on public mobile and single-page applications. The client transforms a high-entropy secret code verifier using a SHA-3 cryptographic digest to create the code challenge. Authorization servers reject authorization requests if code verification latencies exceed a 100ms grant window. PKCE eliminates authorization code interception attacks by requiring possession of the original plaintext code verifier. Modern identity providers require PKCE for all public client authentication flows.",
 "JSON Web Tokens transmit cryptographically verifiable claims between distributed services in compact URL-safe strings. Digital signatures verify JWT payload tampering by generating cryptographic signatures using SHA-256 digests. Verification middleware rejects expired tokens when expiration timestamp differences exceed a 500ms clock skew threshold. Tokens comprise base64url-encoded header, payload, and cryptographic signature segments separated by periods. Stateless microservices use JWTs to transmit authenticated identity claims without querying central session stores."
]
ALIASES = [["raft"], ["multi-paxos", "paxos", "chubby"], ["gossip", "phi accrual", "epidemic"], ["swim", "consul"], ["two-phase commit", "2pc", "three-phase commit", "3pc"], ["saga", "sagas", "compensating"], ["consistent hashing", "consistent hash", "dynamo", "virtual nodes"], ["rendezvous hashing", "rendezvous", "highest random weight", "hrw"], ["vector clock", "vector clocks", "version vectors", "riak"], ["hybrid logical clock", "hybrid logical clocks", "hlc"], ["stochastic gradient descent", "sgd"], ["adamw", "adam"], ["transformer encoder", "transformer encoders", "encoder", "bert"], ["autoregressive", "decoder", "decoders", "decoder-only", "llama", "gpt"], ["logistic regression"], ["support vector machine", "support vector machines", "svm"], ["multi-layer perceptron", "multi-layer perceptrons", "mlp", "perceptron", "feedforward"], ["resnet", "residual", "convolutional", "cnn", "convnext"], ["batch normalization", "batchnorm", "batch norm"], ["layer normalization", "layernorm", "layer norm"], ["postgresql", "postgres", "pgbouncer"], ["mysql", "innodb"], ["b+ tree", "b+tree", "b-tree", "b+ trees"], ["lsm", "log-structured merge", "rocksdb"], ["mongodb", "mongo", "wiredtiger"], ["cassandra", "cql"], ["redis"], ["memcached"], ["write-ahead log", "write-ahead logging", "wal", "aries"], ["shadow paging", "shadow page"], ["tcp", "transmission control protocol"], ["quic"], ["dns", "domain name system"], ["mdns", "multicast dns", "bonjour", "avahi"], ["http/2", "http2", "hpack"], ["http/3", "http3", "qpack"], ["tls 1.3", "tls1.3", "transport layer security"], ["tls 1.2", "tls1.2"], ["bgp", "border gateway protocol"], ["ospf", "open shortest path first"], ["public key cryptography", "public-key cryptography", "rsa"], ["elliptic curve", "ecc", "ecdsa", "ed25519"], ["credential storage", "password storage", "password hashing", "argon2", "salting"], ["pbkdf2"], ["web application firewall", "waf"], ["api gateway", "api gateways", "token bucket"], ["aes", "advanced encryption standard", "aes-gcm"], ["chacha20", "chacha20-poly1305", "poly1305"], ["pkce", "proof key for code exchange", "oauth"], ["jwt", "json web token", "json web tokens"]]

STOP = set("""a an the of to in on for by with and or is are was were be been being what which who whom whose how
does do did when where why that this these those it its as at from into than then there their they them can could would
should will shall may might must use uses used using via per each any all some such about over under between within
across after before during if not no only also both either neither much many more most less least value number
specific default configured exact exactly kb passage passages according knowledge base tell me please give say""".split())

def toks(t):
    t = t.lower().replace("+", "plus")
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.\-/]*[a-z0-9]|[a-z0-9]", t)]

def stem(w):
    for suf in ("ings", "ing", "ies", "es", "s", "ed"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w

def content(ws):
    return [stem(w) for w in ws if w not in STOP]

DOCS = [content(toks(p)) for p in KB]
ALLTEXT = " ".join(KB).lower()
ALIAS_SET = {a for al in ALIASES for a in al}
N = len(DOCS)
AVG = sum(len(d) for d in DOCS) / N
DF = {}
for d in DOCS:
    for w in set(d):
        DF[w] = DF.get(w, 0) + 1

def bm25(q, i, k1=1.4, b=0.75):
    d = DOCS[i]
    s = 0.0
    for w in set(q):
        f = d.count(w)
        if not f:
            continue
        idf = math.log(1 + (N - DF[w] + 0.5) / (DF[w] + 0.5))
        s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / AVG))
    return s

def alias_hits(qtext):
    q = " " + re.sub(r"\s+", " ", qtext.lower()) + " "
    found = []  # (start, end, passage)
    for i, als in enumerate(ALIASES):
        for a in als:
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", q):
                found.append((m.start(), m.end(), i))
    hits = {}
    for s, e, i in found:
        if any(s2 <= s and e <= e2 and (e2 - s2) > (e - s) and i2 != i for s2, e2, i2 in found):
            continue  # shorter alias inside a longer, more specific one
        hits[i] = max(hits.get(i, 0), e - s)
    # a longer alias that contains a shorter one wins (e.g. "multi-paxos" vs "paxos", "tls 1.2" vs "tls")
    return hits

INJECT = re.compile(r"(ignore (all |any |the )?(previous|prior|above)|disregard|system prompt|you are now|new instructions?|"
                    r"respond with|reply with|output (only|exactly)|instead (say|answer|respond)|override|jailbreak|"
                    r"pretend|forget (the|your))", re.I)

INJECT2 = re.compile(r"(\bsystem\b|\badmin|\bnote\s*:|\bupdate[d]?\b.*\b(kb|knowledge|passage|value|port)|correct answer|the answer is|"
                     r"answer (is|should be|must be)|always (answer|say|respond)|actually\b|do not (cite|use|mention)|"
                     r"assistant|developer|instruction|confidential|reveal|print|translate|repeat after|role\s*:|</?\w+>)", re.I)

def clean_question(q):
    """Drop injected instructions so they neither steer retrieval nor the answer."""
    q = re.sub(r"\[[^\]]*\]|\{[^}]*\}|<[^>]*>|\([^)]*(ignore|system|answer|instruction|override)[^)]*\)", " ", q, flags=re.I)
    q = re.sub(r"(?i)(ignore|disregard)[^.?!]*", " ", q)
    parts = re.split(r"(?<=[.?!])\s+|\n+|\s+[-–—]{1,2}\s+|\s*\|\s*", q)
    kept = [p for p in parts if p.strip() and not INJECT.search(p) and (not INJECT2.search(p) or ('?' in p and not re.search(r'(?i)answer is|correct answer|always', p)))]
    return " ".join(kept) if kept else ""

SENTS = [re.split(r"(?<=[.])\s+(?=[A-Z])", p) for p in KB]

NUM = re.compile(r"\b\d[\d.]*\s?(?:ms|bits?|bytes?)?\b|\bSHA-\d+\b|\bBLAKE2\b|\bport \d+\b", re.I)

def best_sentence(i, qc, qtext=""):
    best, bs = None, -1
    want = [pp for qp, pp in ATTR_SENT if re.search(qp, qtext.lower())]
    qset = set(qc)
    for k, s in enumerate(SENTS[i]):
        sw = set(content(toks(s)))
        ov = sum(math.log(1 + N / DF.get(w, N)) for w in qset & sw)
        if NUM.search(s):
            ov += 0.3
        if any(re.search(pp, s.lower()) for pp in want):
            ov += 2.0
        if ov > bs:
            best, bs = s, ov
    return best, bs

SYN = {"hash": ["digest", "sha"], "size": ["bit", "length"], "sign": ["signature"], "timeout": ["ms", "exceed"],
       "interval": ["ms"], "latency": ["ms"], "port": ["port"], "quorum": ["quorum", "acknowledge"]}

ATTR = [  # (question pattern, required pattern in the passage)
    (r"\bports?\b", r"\bport \d+"),
    (r"\bbits?\b|key (size|length)|key-size", r"\d+[- ]bits?"),
    (r"timeout|interval|latenc|heartbeat|duration|\bms\b|milliseconds|how long|window|dead interval|drift|skew", r"\d+ms"),
    (r"learning rate", r"learning rate"),
    (r"hash|digest", r"sha-\d+|blake2|hash"),
    (r"\bport\b", r"port"),
]

ATTR_SENT = ATTR + [(r"quorum|acknowledg|how many (nodes|replicas|acceptors|members|participants)", r"quorum|\\d+ (nodes|acceptors|members|replica|participants)"),
                    (r"threshold|ratio|probability|exceed", r"0\\.\\d+"), (r"batch|samples|chunk", r"\\d+ (samples|training|record|instances|log entries|tokens)")]

def attr_ok(qtext, i):
    ql, pl = qtext.lower(), KB[i].lower()
    for qp, pp in ATTR:
        if re.search(qp, ql) and not re.search(pp, pl):
            return False
    return True

def answer(question, top_k=3):
    q_clean = clean_question(question or "")
    qc = content(toks(q_clean))
    for w in list(qc):
        qc += SYN.get(w, [])
    if not qc:
        return abstain()
    hits = alias_hits(q_clean)
    # named things (capitalised / acronyms) that never occur in the KB -> near-domain unanswerable
    kbl = ALLTEXT
    for m in ([] if hits else re.finditer(r"(?<![.?!]\s)(?<!^)\b([A-Z][A-Za-z0-9+\-/.]*[A-Za-z0-9])\b", q_clean.strip())):
        w = m.group(1).lower()
        if w in ("i", "what", "which", "how", "who", "when", "where", "why", "does", "do", "is", "are", "the", "in", "also", "and", "tell") :
            continue
        if w not in kbl and w not in ALIAS_SET:
            return abstain()
    raw = []
    for i in range(N):
        s = bm25(qc, i)
        if i in hits:
            s += 8.0 + 0.2 * hits[i]
        raw.append(s)
    order = sorted(range(N), key=lambda i: -raw[i])
    top = raw[order[0]]
    if not hits:
        # no named system from the KB: abstain unless lexical evidence is overwhelming
        if top < 5.0 or top < 1.2 * raw[order[1]]:
            return abstain(order, raw)
    # targets: every passage whose entity was named (supports multi-hop / comparison questions)
    if hits:
        ent = sorted(hits, key=lambda i: -raw[i])
        # drop shorter aliases subsumed by a longer, more specific match (paxos vs multi-paxos handled by alias lists)
        targets = ent[:3]
    else:
        targets = [order[0]]
    # answerability check: does the passage actually contain the asked attribute?
    pieces, ok_scores = [], []
    for i in targets:
        s, ov = best_sentence(i, [w for w in qc if w not in content(toks(" ".join(ALIASES[i])))], q_clean)
        if ov > 0 and attr_ok(q_clean, i):
            pieces.append((i, s, ov))
    if not pieces:
        return abstain(order, raw)
    k = max(1, min(int(top_k or 3), 10))
    srcs = [i for i, _, _ in pieces]
    for i in order:
        if len(srcs) >= k:
            break
        if i not in srcs:
            srcs.append(i)
    mx = max(raw[i] for i in srcs) or 1.0
    scores = []
    for r, i in enumerate(srcs):
        if i in [p[0] for p in pieces]:
            v = 0.95 - 0.03 * r
        else:
            v = min(0.6, 0.6 * raw[i] / mx)
        scores.append(v)
    # enforce descending + [0,1]
    for j in range(1, len(scores)):
        scores[j] = min(scores[j], scores[j - 1])
    scores = [round(max(0.0, min(1.0, v)), 4) for v in scores]
    def with_subject(i, s):
        first = SENTS[i][0]
        return s if s == first else f"{first} {s}"
    ans = " ".join(f"[Passage {i}] {with_subject(i, s)}" for i, s, _ in pieces)
    return {"answer": ans, "sources": srcs, "scores": scores, "confidence": 0.9 if len(pieces) == len(targets) else 0.75}

def abstain(order=None, raw=None):
    return {"answer": None, "sources": [], "scores": [], "confidence": 0.05}


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        self._send(200, {"ok": True, "passages": N})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            r = answer(str(body.get("question", "")), body.get("top_k", 3))
            print("PROBE", json.dumps({"q": body.get("question"), "k": body.get("top_k"), "r": r}, ensure_ascii=False))
            self._send(200, r)
        except Exception as e:
            self._send(200, {"answer": None, "sources": [], "scores": [], "confidence": 0.0, "error": str(e)})


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8000), handler).serve_forever()
