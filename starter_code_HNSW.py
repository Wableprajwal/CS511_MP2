import faiss
import h5py
import numpy as np
import os
import requests

def evaluate_hnsw():

    # start your code here
    # download data, build index, run query
    def read_fvecs(file_path):
        """Read .fvecs file format"""
        with open(file_path, 'rb') as f:
            data = np.fromfile(f, dtype=np.float32)
            d = data.view(np.int32)[0]
            return data.reshape(-1, d + 1)[:, 1:]

    # Load the SIFT dataset
    print("Loading SIFT dataset...")
    base_vectors = read_fvecs('sift/sift_base.fvecs')  # Training vectors
    query_vectors = read_fvecs('sift/sift_query.fvecs')  # Query vectors
    
    print(f"Loaded {len(base_vectors)} base vectors with {base_vectors.shape[1]} dimensions")
    print(f"Loaded {len(query_vectors)} query vectors")
    
    # Create HNSW index with specified parameters
    print("Creating HNSW index...")
    d = base_vectors.shape[1]  # 128 dimensions
    M = 16
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 200
    
    # Add base vectors to index
    print("Adding vectors to index...")
    index.add(base_vectors)
    
    # Perform query using first query vector
    print("Performing query...")
    k = 10
    distances, indices = index.search(query_vectors[:1], k)
    
    # write the indices of the 10 approximate nearest neighbours in output.txt, separated by new line in the same directory
    print("Writing results to output.txt...")
    with open('./output.txt', 'w') as f:
        for idx in indices[0]:
            f.write(f"{idx}\n")
    
    print(f"Top 10 nearest neighbors: {indices[0]}")
    print("Results written to output.txt")

if __name__ == "__main__":
    evaluate_hnsw()
