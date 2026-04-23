import numpy as np

def engineer_features(angles):
    
    A = np.asarray(angles, dtype=np.float64)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    assert A.shape[1] == 6, f"expected 6 joint angles, got {A.shape[1]}"

    s = np.sin(A)                 
    c = np.cos(A)                

    
    pair_terms = []
    for i in range(6):
        for j in range(i + 1, 6):
            pair_terms.append(s[:, i] * s[:, j])
            pair_terms.append(c[:, i] * c[:, j])
            pair_terms.append(s[:, i] * c[:, j])
            pair_terms.append(c[:, i] * s[:, j])

    pair_terms = np.stack(pair_terms, axis=1) 

    # Concatenate: raw + sin + cos + interactions
    feats = np.concatenate([A, s, c, pair_terms], axis=1)
    return feats.astype(np.float32)
