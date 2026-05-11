# Distributed Matrix Multiplication Cluster

A from-scratch distributed computing system in C++ that offloads massive matrix multiplications (C = A × B) across multiple machines on a LAN. Instead of one machine doing all the work, the computation is split into row-chunks and farmed out to several worker nodes in parallel, coordinated by a central master node.

---

## The Big Picture

```
  +----------+          +----------+
  |  CLIENT  |  ——————> |  MASTER  | <——————  Worker 1
  | (sends   |  <—————— |  (coord- |  <——————  Worker 2
  |  A and B)|  result  |  inates) |  <——————  Worker 3
  +----------+          +----------+          ...
```

1. **Client** generates matrices A and B, sends them to the Master.
2. **Master** receives them, slices A into row-chunks (tasks), and dispatches chunks to Workers.
3. Each **Worker** receives its chunk of A rows + the full matrix B, computes the corresponding rows of C = A×B, and sends results back.
4. Master assembles the full result matrix C and sends it back to the Client.
5. Client validates the result by spot-checking a few cells against CPU brute-force.

---

## File Structure

```
demo/
├── master.cpp      ← The central coordinator node
├── worker.cpp      ← The compute node (run on each machine)
├── client2.cpp     ← The client: submits jobs & runs benchmarks   [MAIN CLIENT]
├── plot.py         ← Reads results.csv and plots N vs Time graph
├── results.csv     ← Benchmark output from client2 (final data)
```

The **active files** you care about are: `master.cpp`, `worker.cpp`, `client2.cpp`, `plot.py`, `results.csv`.

---

## Ports Used

| Port | Purpose |
|------|---------|
| `8080` | Master listens for incoming **Worker** connections |
| `8082` | Master listens for incoming **Client** connections |

Both ports are hardcoded constants at the top of `master.cpp`.

---

## How Each Component Works

### `master.cpp` — The Brain

The master is a long-running server. Its `main()` spawns two listeners in parallel:
- A background thread on port `8080` that accepts any number of workers via `accept()`, spawning a detached `handle_worker()` thread per connection.
- The main thread on port `8082` that accepts client jobs one at a time (serialized with `mtx_job`).

**Job lifecycle on the master:**

When a client connects, `handle_client()`:
1. Receives N (matrix dimension) from the client.
2. Receives full matrices A and B over the socket.
3. Slices A into tasks of `CHUNK_SIZE = 512` rows each. For an N=1024 matrix, that's 2 tasks (rows 0–511, rows 512–1023).
4. Loads all task indices into a `queue<int> pending_tasks`.
5. Sets `is_job_active = true`, sets `tasks_remaining = num_tasks`, stores `current_N = N`.
6. Calls `cv_job_start.notify_all()` — this wakes up all sleeping worker threads simultaneously.
7. Waits on `cv_job_done` until `tasks_remaining == 0`.
8. Sends the assembled result matrix C back to the client.

When a worker connects, `handle_worker()`:
1. Blocks on `cv_job_start.wait()` until a job is active.
2. Sends N to the worker. Worker replies `'Y'` or `'N'` depending on whether it already has matrix B cached. If `'Y'`, master sends the full B matrix to this worker.
3. Enters the **sliding window dispatch loop**:
   - Maintains an `in_flight` queue of size up to `WINDOW_SIZE = 2`.
   - While `in_flight.size() < WINDOW_SIZE`: lock `mtx_pool`, pop a task from `pending_tasks`, mark it assigned, send `start_row` + `num_rows` + the corresponding rows of A to the worker, push task index to `in_flight`.
   - Then block on receiving the result for `in_flight.front()`, write it directly into the correct position of C, decrement `tasks_remaining`, pop from `in_flight`.
   - If `tasks_remaining == 0`, fires `cv_job_done.notify_all()` to unblock the client handler.
   - If `in_flight` is empty but `tasks_remaining > 0`, sleeps 100ms and loops — other workers may still be finishing.
4. Sends a kill signal (`-1`) to tell the worker to exit its loop.

**Fault tolerance:** If a worker disconnects mid-job (any exception in the `try` block), the `catch(...)` block reclaims all in-flight tasks: marks them `assigned = false` and pushes them back into `pending_tasks` so other workers can pick them up.

**Key synchronization primitives:**
- `mtx_job` — ensures only one client job runs at a time (no two clients can pollute each other's A/B/C globals).
- `mtx_pool` — protects `task_pool`, `pending_tasks`, `tasks_remaining`, `is_job_active`.
- `cv_job_start` — workers block here until a job arrives.
- `cv_job_done` — client handler blocks here until all tasks finish.
- `atomic<bool> is_job_active`, `atomic<int> tasks_remaining` — safe cross-thread reads without locking.

---

### `worker.cpp` — The Compute Engine

The worker is also a long-running process. It connects to the master on port `8080` and waits for tasks.

**Internal architecture — producer/consumer pipeline:**

The worker runs three concurrent threads:
1. **Network thread (main):** Receives task packets from master (start_row, num_rows, A_rows), wraps them in `TaskPkg`, and pushes to `in_q`. Also reads from `out_q` and sends completed `ResPkg` result rows back to master.
2. **Compute threads (multiple, one per hardware CPU core):** Each calls `in_q.pop()` in a loop, processes the task, puts result in `out_q`. These run hot.

**The `SafeQueue<T>` template:**  
A thread-safe queue using `mutex` + `condition_variable`. `push()` notifies waiting threads; `pop()` blocks until an item is available or `running` is set to false (for clean shutdown).

**Compute optimization — AVX/SIMD:**  
Each compute thread does the actual dot product loop for its assigned rows of A against the full matrix B. B is stored **transposed** (`BT`) on the worker so memory access is cache-friendly (sequential reads on both sides of the multiply). The inner loop uses AVX intrinsics (`_mm256_*`) to process 8 floats at once on x86 hardware, with a scalar fallback for the remainder.

**B matrix caching:**  
When the worker starts, it sends `'Y'` to the master if it hasn't received B for this job yet, triggering a full B transfer. For sequential jobs with the same N, B is already stored — it sends `'N'` and skips the transfer, saving significant time on repeated runs.

**Memory management:**  
Task buffers (`A_rows`, `C_rows`) are allocated with `new float[]` directly (no `std::vector`) to avoid zero-initialization overhead on large allocations. They are `delete[]`'d after result is sent back.

**Error handling:**  
`recv_all` / `send_all` return `-1` on any socket failure. The main network loop checks every call; if it fails, `running` is set to false, compute threads drain and exit via `SafeQueue::pop()`'s `running` guard.

---

### `client2.cpp` — Benchmark Client

Connects to master on port `8082`. Runs a benchmark loop:

```
for N = 512 to 8192, step 256:
    generate random N×N matrices A and B
    send N, then A, then B to master
    start timer
    receive result C from master
    stop timer
    validate C (5 random spot-checks vs brute-force CPU)
    log (N, time) to results.csv
```

**Validation logic:**  
For each spot-check, picks a random (row, col), computes the expected dot product `sum(A[row][k] * B[k][col])` for all k on the CPU, and compares against `C[row][col]`. Accepts floating-point errors up to `0.01f` (accumulated rounding from float arithmetic). Prints `PASSED` or `FAILED`.

**Chunked socket transfers:**  
`send_all` / `recv_all` loop in 64KB chunks (matching master and worker). This prevents `WSAENOBUFS` crashes that happen when you try to send gigabytes in one `send()` call. The old `client.cpp` used 10MB chunks which was unstable.

---

### `plot.py` — Visualization

Reads `results.csv` (columns: `N`, `Time`) and plots a line chart of matrix size vs wall-clock time. Annotates each point with its time value. Run after a benchmark:

```bash
python plot.py
```

Requires `matplotlib`. Output is an interactive window (not saved to file automatically).

---

## How to Build

All three C++ files are Windows-only (Winsock2). Compile as **64-bit (x64)** — 32-bit will crash on large matrices due to address space limits.

**Using g++ (MinGW):**
```bash
# Master
g++ -O2 -o master.exe master.cpp -lws2_32 -std=c++17

# Worker
g++ -O2 -mavx2 -o worker.exe worker.cpp -lws2_32 -std=c++17 -lpthread

# Client
g++ -O2 -o client2.exe client2.cpp -lws2_32 -std=c++17
```

**Using MSVC (Visual Studio):**  
Create an x64 project, add the `.cpp` file, link `ws2_32.lib`. Enable `/O2` optimization and `/arch:AVX2` for the worker.

---

## How to Run

### Step 1 — Find the Master's IP
On the master machine, run `ipconfig` and note the IP (e.g., `192.168.137.1`). This is a Windows hotspot IP if you're connecting phones/laptops over a mobile hotspot.

### Step 2 — Start the Master
```
master.exe
```
Output:
```
=================================================
[SYS] MASTER CLUSTER CONTROLLER LIVE (v2 Optimized)
[SYS] Listening for WORKERS on Port 8080
[SYS] Listening for CLIENTS on Port 8082
=================================================
```

### Step 3 — Start Workers (on other machines or same machine)
Edit the `MASTER_IP` constant in `worker.cpp` to match Step 1, recompile, then:
```
worker.exe
```
You can start as many workers as you have machines. Each one connects to port `8080` and sleeps until a job arrives.

### Step 4 — Run the Client
Edit `MASTER_IP` in `client2.cpp` if needed, recompile, then:
```
client2.exe
```
The benchmark loop runs automatically. Results are written to `results.csv`.

### Step 5 — Plot Results
```
python plot.py
```

---

## Configuration Constants (things you might want to tweak)

| Constant | File | Default | What it does |
|---|---|---|---|
| `CHUNK_SIZE` | master.cpp | `512` | Number of rows per task. Smaller = more tasks = finer load balancing but more overhead. |
| `WINDOW_SIZE` | master.cpp | `2` | How many tasks to pipeline to each worker before waiting for a result. Higher = better overlap but more memory in-flight. |
| `SOCK_BUFFER_SIZE` | master.cpp / worker.cpp | `64 MB` | TCP socket send/recv buffer size. Increase if throughput saturates on fast LAN. |
| `LOW_N` / `HIGH_N` / `JUMP` | client2.cpp | `512` / `8192` / `256` | Benchmark range and step size. |
| `MASTER_IP` | worker.cpp / client2.cpp | `192.168.137.1` | Change to whatever the master machine's IP is. |


---
