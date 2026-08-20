def hamming_distance(seq1, seq2):
    """
    Calculate the Hamming distance between two sequences.
    
    Parameters:
    seq1 (str): First sequence.
    seq2 (str): Second sequence.
    
    Returns:
    int: Hamming distance between the two sequences.
    """
    if len(seq1) != len(seq2):
        raise ValueError("Sequences must be of equal length")
    
    return sum(el1 != el2 for el1, el2 in zip(seq1, seq2))