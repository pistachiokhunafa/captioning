import torch

from src.data import END, MAX_LEN, START
from src.decode import beam_search, greedy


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


class Lookup(torch.nn.Module):
    """Fake decoder with hand-set probabilities: table[prefix of emitted words] = {word: prob}.
    Unlisted prefixes end the caption. State = the prefix (B, t) so beams can be re-indexed."""

    def __init__(self, table, default=None, vocab=10, n=4):
        super().__init__()
        self.table, self.default, self.vocab, self.n = table, default, vocab, n

    def init_state(self, feats):
        return torch.zeros(feats.size(0), 0, dtype=torch.long)

    def step(self, prev, state, feats):
        if not (state.size(1) == 0 and (prev == START).all()):
            state = torch.cat([state, prev.unsqueeze(1)], dim=1)
        probs = torch.full((prev.size(0), self.vocab), 1e-6)
        for i, prefix in enumerate(state.tolist()):
            dist = self.table.get(tuple(prefix)) or (self.default(prefix) if self.default else {END: 1.0})
            for w, p in dist.items():
                probs[i, w] = p
        return probs.log(), torch.full((prev.size(0), self.n), 1.0 / self.n), state


def test_beam_k1_equals_greedy():
    model = Lookup({(): {4: 0.6, 5: 0.4}, (4,): {6: 0.7, END: 0.3}, (4, 6): {END: 0.9, 7: 0.1}})
    feats = torch.zeros(1, 4, 8)
    assert beam_search(model, feats, k=1)[0] == greedy(model, feats)[0][0] == [4, 6]


def test_length_normalisation_prefers_longer_correct_caption():
    # raw log-prob prefers stopping at once (-0.69 vs -1.27); /len^0.7 prefers the 2-word caption
    model = Lookup({(): {END: 0.5, 4: 0.5}, (4,): {5: 0.7, END: 0.3}, (4, 5): {END: 0.8, 6: 0.2}})
    feats = torch.zeros(1, 4, 8)
    assert beam_search(model, feats, k=3, length_penalty=0.7)[0] == [4, 5]
    assert beam_search(model, feats, k=3, length_penalty=0.0)[0] == []


def test_no_immediate_repeats():
    # rows sum to 1 (log_softmax renormalises). Unblocked, "4 4" is best; blocked, only "4" remains.
    model = Lookup({(): {4: 1.0}, (4,): {4: 0.9, END: 0.1}, (4, 4): {END: 1.0}})
    feats = torch.zeros(1, 4, 8)
    words, _ = beam_search(model, feats, k=3)
    assert all(a != b for a, b in zip(words, words[1:])) and words == [4]
    assert beam_search(model, feats, k=3, block_repeat=False)[0] == [4, 4]


def test_beam_max_length_and_attention_rows():
    alternate = lambda prefix: {5 if prefix and prefix[-1] == 4 else 4: 0.99}   # never says <end>
    words, alphas = beam_search(Lookup({}, default=alternate), torch.zeros(1, 4, 8), k=3)
    assert len(words) == MAX_LEN and alphas.shape == (MAX_LEN, 4)


def test_greedy_follows_argmax_and_stops_at_end():
    model = Scripted([[4, 5, 6, END], [7, END]])
    words, alphas = greedy(model, torch.zeros(2, 4, 8))
    assert words == [[4, 5, 6], [7]]
    assert alphas[0].shape == (3, 4) and alphas[1].shape == (1, 4)


def test_greedy_max_length():
    words, alphas = greedy(Scripted([[4]]), torch.zeros(1, 4, 8))   # never emits <end>
    assert len(words[0]) == MAX_LEN and alphas[0].shape[0] == MAX_LEN
