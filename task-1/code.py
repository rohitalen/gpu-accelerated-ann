# FULL WORKING CODE

import cupy as cp
import numpy as np

distance_kernels_optimized = cp.RawModule(code=r'''
extern "C" __global__
void cosine_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float dot = 0.0, normX = 0.0, normY = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        dot += X[i] * Y[i];
        normX += X[i] * X[i];
        normY += Y[i] * Y[i];
    }

    // Parallel reduction using warp-level shuffle
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
        normX += __shfl_down_sync(0xffffffff, normX, offset);
        normY += __shfl_down_sync(0xffffffff, normY, offset);
    }

    if (tid == 0) {
        *result = 1 - dot / (sqrt(normX) * sqrt(normY));
    }
}

extern "C" __global__
void l2_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float sum = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        float diff = X[i] - Y[i];
        sum += diff * diff;
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (tid == 0) {
        *result = sqrt(sum);
    }
}

extern "C" __global__
void dot_product(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float dot = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        dot += X[i] * Y[i];
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    }

    if (tid == 0) {
        *result = dot;
    }
}

extern "C" __global__
void manhattan_distance(const float* X, const float* Y, float* result, int D) {
    int tid = threadIdx.x;
    float sum = 0.0;

    for (int i = tid; i < D; i += blockDim.x) {
        sum += fabsf(X[i] - Y[i]);
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (tid == 0) {
        *result = sum;
    }
}
''')

# Load optimized kernels
cosine_distance_kernel_opt = distance_kernels_optimized.get_function("cosine_distance")
l2_distance_kernel_opt = distance_kernels_optimized.get_function("l2_distance")
dot_product_kernel_opt = distance_kernels_optimized.get_function("dot_product")
manhattan_distance_kernel_opt = distance_kernels_optimized.get_function("manhattan_distance")

def knn_gpu_optimized(A, x, K):
    """
    Compute K nearest neighbors using a single kernel for L2 distances.
    A: (N, D) CPU array
    x: (D,)   CPU array
    K: int    number of neighbors
    """
    # Convert to GPU
    A_gpu = cp.asarray(A, dtype=cp.float32)
    x_gpu = cp.asarray(x, dtype=cp.float32)

    N, D = A.shape
    distances_gpu = cp.zeros(N, dtype=cp.float32)

    # Guard against K > N
    K = min(K, N)

    # Launch the kernel to compute L2 distances
    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

    l2_distance_kernel_opt((blocks_per_grid,), (threads_per_block,),
                           (A_gpu, x_gpu, distances_gpu, N, D))

    # Partial sort for top-K
    top_k_idx_gpu = cp.argpartition(distances_gpu, K - 1)[:K]
    top_k_sorted_gpu = top_k_idx_gpu[cp.argsort(distances_gpu[top_k_idx_gpu])]

    return cp.asnumpy(top_k_sorted_gpu)

def our_knn_gpu(N, D, A, X, K, metric="l2"):
    A = A.astype(cp.float32)
    X = X.astype(cp.float32)
    distances = cp.empty(N, dtype=cp.float32)

    if metric != "l2":
        raise NotImplementedError("Only optimized L2 distance supported in this version.")

    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

    l2_distance_kernel_opt(
        (blocks_per_grid,), (threads_per_block,),
        (A, X, distances, N, D)
    )

    knn_indices = cp.argsort(distances)[:K]
    return cp.asnumpy(knn_indices)




distance_kernel_batched = cp.RawModule(code=r'''
extern "C" __global__
void l2_distance_batched(
    const float* X,      // Query vector (size D)
    const float* Y,      // Batch of vectors (size current_N * D)
    float* distances,    // Output distances (size current_N)
    int D                // Dimension of vectors
) {
    extern __shared__ float shared_sum[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    const float* y = Y + bid * D;
    float sum = 0.0f;

    for (int i = tid; i < D; i += blockDim.x) {
        if (i < D) {  // Guard against out-of-bounds
            float diff = X[i] - y[i];
            sum += diff * diff;
        }
    }

    shared_sum[tid] = sum;
    __syncthreads();

    // Tree reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        distances[bid] = sqrtf(shared_sum[0]);
    }
}
''')


def our_knn_gpu_batched(N, D, A, X, K, metric="l2"):
    # Reshape inputs to 2D and ensure contiguity
    A = cp.ascontiguousarray(A.reshape(N, D).astype(cp.float32))  # (N, D)
    X = cp.ascontiguousarray(X.reshape(1, D).astype(cp.float32))  # (1, D)
    distances = cp.empty(N, dtype=cp.float32)

    kernel = distance_kernel_batched.get_function("l2_distance_batched")

    chunk_size = 1024
    threads_per_block = 128

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        current_N = end - start
        current_chunk = A[start:end]  # Shape (current_N, D)

        shared_mem = threads_per_block * 4  # sizeof(float)=4
        kernel((current_N,), (threads_per_block,),
               (X, current_chunk, distances[start:end], D),
               shared_mem=shared_mem)

    # Synchronize before sorting
    cp.cuda.Device().synchronize()
    knn_indices = cp.argpartition(distances, K)[:K]
    return cp.asnumpy(knn_indices)

#-kmeans gpu2(working one)
import cupy as cp
import numpy as np

# KMeans Function with Convergence Check
def kmeans_gpu(N, D, A, K, n_iters, tol=1e-4):
    """
    Perform KMeans clustering on GPU with early stopping based on centroid convergence.

    Args:
        N (int): Number of data points.
        D (int): Dimensionality of each vector.
        A (cp.ndarray): Input data matrix of shape (N, D).
        K (int): Number of clusters.
        n_iters (int): Maximum number of iterations.
        tol (float): Tolerance for convergence (L2 norm between centroids).

    Returns:
        np.ndarray: Final cluster labels for each data point.
        cp.ndarray: Final centroids (K x D).
    """
    #cp.random.seed(42)
    centroids = A[cp.random.choice(N, K, replace=False)].copy()  # Initial centroids
    labels = cp.zeros(N, dtype=cp.int32)  # Cluster labels

    # --- CUDA Kernel: Assign points to nearest centroid ---
    kmeans_assign_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void assign_clusters(const float* __restrict__ data,
                         const float* __restrict__ centroids,
                         int* __restrict__ labels,
                         const int n, const int k, const int d) {
        extern __shared__ float shared_centroids[];
        int tid = threadIdx.x;
        int gid = blockIdx.x * blockDim.x + tid;

        for (int i = tid; i < k * d; i += blockDim.x) {
            shared_centroids[i] = centroids[i];
        }
        __syncthreads();

        if (gid >= n) return;

        float min_dist = 1e20;
        int best_cluster = 0;

        for (int c = 0; c < k; ++c) {
            float dist = 0.0;
            for (int j = 0; j < d; ++j) {
                float diff = data[gid * d + j] - shared_centroids[c * d + j];
                dist += diff * diff;
            }
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = c;
            }
        }

        labels[gid] = best_cluster;
    }
    ''', 'assign_clusters')

    # --- CUDA Kernel: Accumulate sums for centroid update ---
    accumulate_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void accumulate(const float* __restrict__ data,
                    const int* __restrict__ labels,
                    float* __restrict__ centroids,
                    int* __restrict__ counts,
                    int n, int k, int d) {
        int gid = blockDim.x * blockIdx.x + threadIdx.x;
        if (gid >= n) return;

        int label = labels[gid];
        atomicAdd(&counts[label], 1);

        for (int j = 0; j < d; ++j) {
            atomicAdd(&centroids[label * d + j], data[gid * d + j]);
        }
    }
    ''', 'accumulate')

    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block
    shared_mem_bytes = K * D * 4  # float32 = 4 bytes

    for i in range(n_iters):
        prev_centroids = centroids.copy()

        # Assign clusters to data points
        kmeans_assign_kernel(
            (blocks_per_grid,), (threads_per_block,),
            (A.ravel(), centroids.ravel(), labels, N, K, D),
            shared_mem=shared_mem_bytes
        )

        # Create buffers for new centroids and counts
        new_centroids = cp.zeros_like(centroids)
        counts = cp.zeros(K, dtype=cp.int32)

        # Accumulate sums for centroid updates
        accumulate_kernel(
            (blocks_per_grid,), (threads_per_block,),
            (A.ravel(), labels, new_centroids.ravel(), counts, N, K, D)
        )

        # Avoid divide-by-zero by setting counts to 1 where they are 0
        counts = cp.where(counts == 0, 1, counts)
        new_centroids /= counts[:, None]

        # Check convergence: L2 norm of centroid movement
        shift = cp.linalg.norm(new_centroids - prev_centroids)

        centroids = new_centroids

        if shift < tol:
            print(f"Converged at iteration {i+1} with centroid shift={shift.item():.6f}")
            break

    # Move results back to CPU
    final_labels = labels.get()

    return final_labels, centroids


# ANN with optimized kmeans_gpu and our_knn_gpu

def ann_approximation_torch(N, D, A, X, K, K1=10, K2=5):
    # Step 1: Run KMeans on GPU
    labels_np, centroids_cp = kmeans_gpu(N, D, cp.asarray(A.numpy()), K, 60)

    # Step 2: Find K1 nearest centroids to query using optimized GPU k-NN
    X_np = X.numpy()
    centroids_np = cp.asnumpy(centroids_cp)
    centroid_indices = knn_gpu_optimized(centroids_np, X_np, K1)

    # Step 3: Gather candidate vectors from clusters
    labels_tensor = torch.tensor(labels_np, dtype=torch.long, device=A.device)
    candidate_indices = []

    for cluster_idx in centroid_indices:
        cluster_mask = labels_tensor == cluster_idx
        cluster_points = A[cluster_mask]

        if cluster_points.size(0) == 0:
            continue

        # Convert to NumPy for knn_gpu_optimized
        cluster_points_np = cluster_points.cpu().numpy()

        # Run optimized GPU k-NN in cluster
        knn_in_cluster = knn_gpu_optimized(cluster_points_np, X_np, K2)

        original_indices = cluster_mask.nonzero(as_tuple=True)[0][knn_in_cluster]
        candidate_indices.extend(original_indices.tolist())

    # Step 4: Remove duplicates and limit to K
    candidate_indices = list(dict.fromkeys(candidate_indices))[:K]
    candidates_np = A[candidate_indices].cpu().numpy()

    # Step 5: Final top-K using optimized GPU-based k-NN
    final_knn = knn_gpu_optimized(candidates_np, X_np, K)
    knn_indices = [candidate_indices[i] for i in final_knn]

    return np.array(knn_indices)

import torch
import numpy as np
import cupy as cp
import json
import os

# === Load test metadata ===
save_dir = "/content/drive/MyDrive/ann_test_files"
with open(f"{save_dir}/ann_test.json", "r") as f:
    test_config = json.load(f)

N = test_config["n"]
D = test_config["d"]
K = test_config["k"]
A_file = test_config["a_file"]
X_file = test_config["x_file"]

# === Load data ===
A_np = np.loadtxt(A_file)
X_np = np.loadtxt(X_file)

# === Use optimized KNN for ground truth ===
def exact_knn_optimized(A_np, X_np, K):
    results = knn_gpu_optimized(A_np, X_np, K).tolist()
    return results

# === Approx ANN using our custom pipeline ===
def run_ann_with_our_knn(A_np, X_np, N, D, K):
    A_tensor = torch.tensor(A_np, dtype=torch.float32)
    X_tensor = torch.tensor(X_np, dtype=torch.float32)
    return ann_approximation_torch(N, D, A_tensor, X_tensor, K).tolist()

# === Run exact KNN and ANN ===
knn_indices_all = exact_knn_optimized(A_np, X_np, K)
ann_indices_all = run_ann_with_our_knn(A_np, X_np, N, D, K)
print(knn_indices_all)
print(ann_indices_all)

# === Compute Recall ===
recalls = []
for exact, approx in zip(knn_indices_all, ann_indices_all):
    recall = len(set(exact).intersection(set(approx))) / K
    recalls.append(recall)

avg_recall = np.mean(recalls)

# === Print results ===
print("Sample Exact KNN indices:", knn_indices_all[0])
print("Sample Approx ANN indices:", ann_indices_all[0])
print(f"Average Recall over all queries: {avg_recall:.2%}")

if avg_recall >= 0.7:
    print("✅ Passed: Recall is acceptable.")
else:
    print("❌ Failed: Recall is too low.")


# === Benchmark KNN ===

import cupy as cp
import numpy as np
import time

# --- Distance & CPU kNN ---
def l2_distance(a, b):
    return np.linalg.norm(a - b)

def knn_cpu(A, X, K):
    distances = []
    for i in range(A.shape[0]):
        dist = l2_distance(A[i], X)
        distances.append((dist, i))
    distances.sort(key=lambda x: x[0])
    knn_indices = [idx for _, idx in distances[:K]]
    return np.array(knn_indices)


import numpy as np
import cupy as cp
import time

# Assumed: knn_cpu, our_knn_gpu, our_knn_gpu_batched are defined
# and optimized GPU distance kernels are preloaded.

def benchmark_knn(N_values, D_values, K=10):
    print(f"{'N':>10} | {'D':>3} | {'CPU(s)':>8} | {'Naive GPU(s)':>12} | {'Batch GPU(s)':>12} | {'Naive==CPU':>10} | {'Batch==CPU':>11}")
    print("-" * 80)

    for N in N_values:
        for D in D_values:
            # Generate random dataset
            A_cpu = np.random.rand(N, D).astype(np.float32)
            X_cpu = A_cpu[N // 2]  # Choose middle as query

            # Transfer to GPU
            A_gpu = cp.asarray(A_cpu)
            X_gpu = cp.asarray(X_cpu)

            # Run CPU
            start = time.perf_counter()
            knn_cpu_result = knn_cpu(A_cpu, X_cpu, K)
            end = time.perf_counter()
            cpu_time = end - start

            # Run naive GPU
            start = time.perf_counter()
            knn_naive_result = our_knn_gpu(N, D, A_gpu, X_gpu, K)
            cp.cuda.Device().synchronize()
            end = time.perf_counter()
            naive_time = end - start

            # Run batched GPU
            start = time.perf_counter()
            knn_batched_result = our_knn_gpu_batched(N, D, A_gpu, X_gpu, K)
            cp.cuda.Device().synchronize()
            end = time.perf_counter()
            batched_time = end - start

            # Result comparison (order-agnostic)
            naive_match = np.array_equal(np.sort(knn_naive_result), np.sort(knn_cpu_result))
            batched_match = np.array_equal(np.sort(knn_batched_result), np.sort(knn_cpu_result))

            # Print results
            print(f"{N:10d} | {D:3d} | {cpu_time:8.4f} | {naive_time:12.4f} | {batched_time:12.4f} | {str(naive_match):>10} | {str(batched_match):>11}")

# Example usage
N_values = [4000, 40000, 400000, 1000000]
D_values = [64, 128, 256, 512, 1024]

benchmark_knn(N_values, D_values, K=10)

