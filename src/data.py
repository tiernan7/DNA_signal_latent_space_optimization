import numpy as np
from nupack import *
import json
import torch
from torch import tensor
from torch.utils.data import Dataset
from itertools import product

def random_sequence(length, rng):
    alphabet = ['A', 'T', 'C', 'G']
    seq = "".join(rng.choice(alphabet, size=length))
    return seq


def one_hot(seq):
    mapping = {
        'A': np.array([1, 0, 0, 0]),
        'C': np.array([0, 1, 0, 0]),
        'G': np.array([0, 0, 1, 0]),
        'T': np.array([0, 0, 0, 1])
    }
    
    # Fallback for unknown characters (e.g., 'N' or sequencing errors)
    unknown = np.array([0, 0, 0, 0])
    
    # Standardize to uppercase and retrieve the matching vectors
    return np.array([mapping.get(base, unknown) for base in seq.upper()])



def nupack_dotplot(sequence):
    """
    Return an L x L matrix of pair probabilities.
    """
    my_model = Model(
        material='dna', 
        ensemble='stacking', 
        celsius=37,
        sodium=0.05, 
        magnesium=0.0125)
    return pairs(strands=[sequence], model=my_model).to_array()

def generate_example(length, rng):
    """
    Return:
        sequence [L]
        one_hot_sequence: [L, 4]
        pair_probs:       [L, L]
    """
    sequence = random_sequence(length, rng)
    one_hot_sequence = one_hot(sequence)
    pair_probs = nupack_dotplot(sequence)
    return sequence, one_hot_sequence, pair_probs
    ...

def generate_examples(n, length, seed=42):
    """
    Return N examples.
    """
    rng = np.random.default_rng(seed=seed)
    examples = []
    count = 0
    while len(examples) < n:
        seq, oh, pairs = generate_example(length, rng)
        if not(seq in [ex["sequence"] for ex in examples]):
            examples.append(
                {
                'sequence' : seq,
                "x" : tensor(oh, dtype=torch.float32),
                "y" : tensor(pairs, dtype=torch.float32)
                }
                )
    return examples


def generate_all_examples(length):
    """
    Return all possible sequences of a given length and their corresponding one-hot encodings and pair probabilities.
    """
    alphabet = ['A', 'T', 'C', 'G']
    examples = []
    for seq_tuple in product(alphabet, repeat=length):
        seq = ''.join(seq_tuple)
        oh = one_hot(seq)
        pairs = nupack_dotplot(seq)
        examples.append(
            {
                'sequence' : seq,
                "x" : tensor(oh, dtype=torch.float32),
                "y" : tensor(pairs, dtype=torch.float32)
            }
        )
    return examples

def reconstruct_sequence(indices):
    """
    Convert a one-hot encoded sequence back to a string.
    """
    mapping = {
        0: 'A',
        1: 'C',
        2: 'G',
        3: 'T'
    }
    

    # Map indices back to nucleotides
    return ''.join([mapping[i] for i in indices])

class FoldingDataset(Dataset):
    def __init__(self, examples, transform=None):
        # Initialize data, file paths, or transformations
        self.sequences = [example["sequence"] for example in examples]
        self.input = torch.stack([example["x"] for example in examples])
        self.labels = torch.stack([example["y"] for example in examples])
        self.transform = transform
        
    def __len__(self):
        # Return the total number of samples
        return len(self.input)
        
    def __getitem__(self, idx):
        # Retrieve a single sample and its label at the specified index
        sequence = self.sequences[idx]
        sample_x = self.input[idx]
        sample_y = self.labels[idx]
        
        if self.transform:
            sample_x = self.transform(sample_x)
            
        return sequence, sample_x, sample_y

    def save(self, name):
        """
        Save the dataset to a JSON file.
        """
        data_to_save = [
            {
                "sequence": self.sequences[i],
                "x": self.input[i].tolist(),
                "y": self.labels[i].tolist()
            }
            for i in range(len(self.sequences))
        ]
        
        with open(name, 'w+') as f:
            json.dump(data_to_save, f, indent=4)

    @classmethod
    def load(cls, filename):
        """
        Load the dataset from a JSON file.
        """
        with open(filename, 'r') as f:
            data = json.load(f)
        
        sequences = [item["sequence"] for item in data]
        x = torch.tensor([item["x"] for item in data], dtype=torch.float32)
        y = torch.tensor([item["y"] for item in data], dtype=torch.float32)

        return cls(
            examples=[
                {
                    "sequence": seq,
                    "x": x[i],
                    "y": y[i]
                }
                for i, seq in enumerate(sequences)
            ]
        )