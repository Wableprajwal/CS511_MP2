import faiss 
import os
import diskannpy
import time
import numpy as np
import matplotlib.pyplot as plt
import pickle


# Function to save results to a file
def save_results(results, filename='hnsw_benchmark_results.pkl'):
    """Save benchmark results to a file for later use"""
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {filename}")

def fvecs_read(filename, bounds=None):
    with open(filename, 'rb') as fid:
        d = np.fromfile(fid, dtype=np.int32, count=1)[0]
        if d <= 0:
            print(f"Invalid dimension {d} in file {filename}")
        vec_size = 4 + d * 4
        fid.seek(0, 2)
        total_bytes = fid.tell()
        bmax = total_bytes // vec_size
        a,b = 1,bmax
        if bounds is not None:
            if isinstance(bounds, int):
                b = bounds
            elif isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                a, b = bounds
            else:
                print("bounds must be an integer or a tuple of two integers")
        if a < 1:
            print("Start index a must be >= 1")
        if b > bmax:
            b = bmax
        if b < a:
            return np.array([], dtype=np.float32).reshape(d, 0)
        n = b - a + 1
        fid.seek((a - 1) * vec_size, 0)
        data = np.fromfile(fid, dtype=np.float32, count=(d + 1) * n)
        data = data.reshape(n, d + 1)
        if not np.all(data[:, 0] == data[0, 0]):
            print("Vector dimensions are inconsistent")
        return data[:, 1:].T

def ivecs_read(filename, bounds=None):    
    with open(filename, 'rb') as fid:
        d = np.fromfile(fid, dtype=np.int32, count=1)[0]
        if d <= 0:
            print(f"Invalid number of neighbors {d} in file {filename}")
        vec_size = 4 + d * 4
        fid.seek(0, 2) 
        total_bytes = fid.tell()
        bmax = total_bytes // vec_size 
        a,b = 1,bmax
        if bounds is not None:
            if isinstance(bounds, int):
                b = bounds
            elif isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                a, b = bounds
            else:
                print("bounds must be an integer or a tuple of two integers")
        if a < 1:
            print("Start index a must be >= 1")
        if b > bmax:
            b = bmax
        if b < a:
            return np.array([], dtype=np.int32).reshape(d, 0)
        n = b - a + 1 
        fid.seek((a - 1) * vec_size, 0)
        data = np.fromfile(fid, dtype=np.int32, count=(d + 1) * n)
        data = data.reshape(n, d + 1)
        if not np.all(data[:, 0] == d):
            print("Vector dimensions are inconsistent in the file")
        
        return data[:, 1:].T

def loadData():
    base = fvecs_read('sift/sift_base.fvecs') 
    query = fvecs_read('sift/sift_query.fvecs')  
    gt = ivecs_read('sift/sift_groundtruth.ivecs')  
    print(f"Base shape: {base.shape}, Query shape: {query.shape}, GT shape: {gt.shape}")
    return base, query, gt


def createIndex(data, M=16, efconstruction=200):
    d = data.shape[0]
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = efconstruction
    index.add(data.T)
    return index

def query_index_part1(index, query_vector, efSearch, k):
    index.hnsw.efSearch = efSearch
    _, idx = index.search(query_vector.T, k)
    return idx


def calculate_recall_1(pred_idx, gt, k=1):
    if pred_idx.ndim == 2 and pred_idx.shape[1] == 1:
        pred_idx = pred_idx[:, 0]
    elif pred_idx.ndim == 1:
        pass
    else:
        print(f"Unexpected shape for pred_idx: {pred_idx.shape}")
    
    if gt.ndim != 1:
        print(f"Unexpected shape for gt: {gt.shape}")
        gt = gt[0]  # Take first row if 2D
    
    matches = np.sum(pred_idx == gt)
    recall = matches / len(gt)
    return recall

def part_3():
    """
    Compare HNSW and DiskANN by plotting Latency vs Recall.
    This version matches the notebook's parameter grids and keeps latency in seconds.
    """
    print("Loading data for Part 3...")
    base, query, gt = loadData()
    d = base.shape[0]
    nq = query.shape[1]

    # HNSW Experiment (match notebook)
    hnsw_results = []
    ef_search_values = [10, 30, 50]
    efconstruction_values = [100, 200]

    for efconstruction in efconstruction_values:
        print(f"\n=== Building HNSW index with efConstruction={efconstruction} ===")
        index = createIndex(base, M=32, efconstruction=efconstruction)
        recall_values = []
        latency_values = []

        for ef_search in ef_search_values:
            st = time.time()
            k = 1
            indices = query_index_part1(index, query, ef_search, k)
            latency = (time.time() - st) / nq  # Average latency per query in seconds
            recall = calculate_recall_1(indices, gt)
            recall_values.append(1 - recall)
            latency_values.append(latency)

            print(f"HNSW efSearch={ef_search}, efConstruction={efconstruction}, Latency(s): {latency:.8f}, 1-Recall@1: {1 - recall:.6f}")

        hnsw_results.append((efconstruction, recall_values, latency_values))

    # DiskANN Experiment (match notebook)
    diskann_results = []
    R_values = [8, 16, 32]
    L_values = [10, 30, 50]

    for R in R_values:
        for L in L_values:
            print(f"\n=== Building DiskANN index with R={R}, L={L} ===")
            index_directory = f"diskann_index_R{R}_L{L}"
            os.makedirs(index_directory, exist_ok=True)

            vector_bin_path = f"{index_directory}/train_data.bin"
            # Match notebook write; DiskANN build uses in-memory `data=base.T` below
            base.astype(np.float32).tofile(vector_bin_path)

            # Build DiskANN Index
            start_time = time.time()
            diskannpy.build_memory_index(
                data=base.T,
                distance_metric='l2',
                index_directory=index_directory,
                graph_degree=R,
                complexity=L,
                alpha=1.2,
                num_threads=8,
                use_pq_build=False,
                num_pq_bytes=0,
                use_opq=False
            )
            build_time = time.time() - start_time

            # Load index for querying
            index = diskannpy.StaticMemoryIndex(
                distance_metric='l2',
                dimensions=d,
                num_threads=8,
                initial_search_complexity=L,
                index_directory=index_directory
            )

            # Query DiskANN
            start_time = time.time()
            results = [index.search(q.astype(np.float32), k_neighbors=1, complexity=L)[0][0] for q in query.T]
            search_time = time.time() - start_time
            latency = search_time / nq  # Average query latency in seconds
            recall = np.mean(np.array(results) == gt[0])

            diskann_results.append((R, L, 1 - recall, latency))

            print(f"DiskANN R={R}, L={L}, Build Time: {build_time:.2f}s, Latency(s): {latency:.8f}, 1-Recall@1: {1 - recall:.6f}")

    diskann_results.sort(key=lambda x: x[2])

    # Save results
    save_results(hnsw_results, "hnsw_results.pkl")
    save_results(diskann_results, "diskann_results.pkl")

    # Plot results (style can differ; values match notebook semantics)
    plt.figure(figsize=(12, 7))

    colors = ['#1f77b4', '#2ca02c']  # Blue, Green
    linestyles = ['-', '--']
    markers = ['o', 'D']

    for i, (efconstruction, recall_values, latency_values) in enumerate(hnsw_results):
        plt.plot(recall_values, latency_values, linestyle=linestyles[i], 
                color=colors[i], marker=markers[i], linewidth=2, markersize=8,
                label=f'HNSW (M=32, efC={efconstruction})')
    
    diskann_recall = [x[2] for x in diskann_results]
    diskann_latency = [x[3] for x in diskann_results]
    plt.plot(diskann_recall, diskann_latency, linestyle="--", color="#ff7f0e", 
            marker="s", linewidth=2, markersize=8, label="DiskANN")

    plt.yscale("log")
    plt.xlabel('1 - Recall@1', fontsize=13)
    plt.ylabel('Query Latency (s) log scale', fontsize=13)
    plt.title('HNSW vs DiskANN', fontsize=15, pad=15)
    plt.legend(fontsize=10, frameon=True, fancybox=True, shadow=True)
    plt.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.3)
    plt.tight_layout()
    plt.savefig('part3_plot.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as 'part3_plot.png'")
    plt.close()


if __name__ == "__main__":
    part_3()