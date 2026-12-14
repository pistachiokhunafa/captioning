import torch

from src.data import END, MAX_LEN
from src.decode import greedy


class Scripted(torch.nn.Module):
    """Fake decoder: emits a fixed word sequence per batch item, uniform attention over N cells."""

    def __init__(self, scripts, vocab=10, n=4):
        super().__init__()
        self.scripts, self.vocab, self.n = scripts, vocab, n

    def init_state(self, feats):
        return torch.zeros(feats.size(0), dtype=torch.long)       # state = time step per item

    def step(self, prev, t, feats):
        logits = torch.full((feats.size(0), self.vocab), -1e9)
        for i, script in enumerate(self.scripts):
            word = script[t[i]] if t[i] < len(script) else 5         # keep emitting 5 if no <end>
            logits[i, word] = 0.0
        return logits, torch.full((feats.size(0), self.n), 1.0 / self.n), t + 1


def test_greedy_follows_argmax_and_stops_at_end():
    model = Scripted([[4, 5, 6, END], [7, END]])
    words, alphas = greedy(model, torch.zeros(2, 4, 8))
    assert words == [[4, 5, 6], [7]]
    assert alphas[0].shape == (3, 4) and alphas[1].shape == (1, 4)


def test_greedy_max_length():
    words, alphas = greedy(Scripted([[4]]), torch.zeros(1, 4, 8))   # never emits <end>
    assert len(words[0]) == MAX_LEN and alphas[0].shape[0] == MAX_LEN
