# Word2Vec — Skip-gram with Negative Sampling

Implementation of [Mikolov et al., 2013](https://arxiv.org/abs/1301.3781) from scratch in PyTorch.

## Dataset
**Tiny Shakespeare** (~208K tokens) — complete works of Shakespeare, open source.  
Source: [karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

## Model
- **Architecture**: Skip-gram (predicts context words from a center word)
- **Training objective**: Negative Sampling (paper eq. 4)
- **Embedding dimension**: 100
- **Vocabulary**: 3,225 words (frequency ≥ 5)
- **Window size**: 5 (dynamic — paper §3.1)
- **Negative samples**: K = 10 per pair (paper §2.2)
- **Optimizer**: Adam, lr=0.001, cosine annealing over 20 epochs
- **Training pairs**: ~1.17M skip-gram pairs

## Results

### Training
Loss decreased from **3.70 → 2.94** over 20 epochs.

### Similarity examples
| Word | Top similar |
|------|-------------|
| `king` | richard, crown, title, regal |
| `heart` | soul, sorrow, lace, joys |
| `war` | civil, foreign, enmity, armed |
| `night` | day, noon, morrow, rest |
| `death` | exile, slaughter, cruel, threaten |

### Cosine similarities (selected pairs)
| Pair | Score |
|------|-------|
| (love, heart) | +0.46 |
| (night, day)  | +0.57 |
| (death, life) | +0.52 |
| (king, queen) | +0.28 |

### t-SNE
Semantic clusters (Royalty, War, Love, Death, Nature, Emotion) show visible separation in 2D projection.

## Paper → Code Mapping
| Paper concept | Code location |
|---|---|
| Skip-gram (§1) | `build_skipgram_pairs()` |
| Dynamic window (§3.1) | `random.randint(1, WINDOW_SIZE)` |
| Negative Sampling objective (§2.2, eq.4) | `Word2Vec.forward()` |
| 3/4 power noise distribution (§2.2) | `word_counts ** 0.75` |
| Two weight matrices W, W' (Fig.1) | `self.center`, `self.context` |
| Vector arithmetic analogies (§4) | `analogy()` |

## Usage
Open `word2vec_skipgram.ipynb` in Google Colab. All dependencies are installed in cell 1. The notebook runs fully on CPU (≈8 min) or GPU (≈2 min).

## File Structure
```
word2vec_skipgram.ipynb   # Main Colab notebook
README.md                 # This file
```

## Collaborator
GitHub: `birukabza`
