"""Fixed-corpus CIDEr-D reward on Karpathy tokens."""
from collections import Counter
from math import exp, log, sqrt


def ngrams(tokens):
    return Counter(tuple(tokens[i:i + n]) for n in range(1, 5)
                   for i in range(len(tokens) - n + 1))


class CiderReward:
    def __init__(self, rows):
        if not rows:
            raise ValueError('Empty training reference corpus')
        self.df = Counter()
        self.references = {row['image_id']: row['captions'] for row in rows}
        self.log_docs = log(len(rows))
        for captions in self.references.values():
            self.df.update({gram for caption in captions for gram in ngrams(caption)})

    def vector(self, tokens):
        weights = [{} for _ in range(4)]
        for gram, count in ngrams(tokens).items():
            weights[len(gram) - 1][gram] = count * (self.log_docs - log(max(1, self.df[gram])))
        norms = [sqrt(sum(value * value for value in order.values())) for order in weights]
        # Match the COCO scorer's length convention (number of bigrams).
        return weights, norms, max(0, len(tokens) - 1)

    def similarity(self, candidate, reference):
        weights, norms, length = candidate
        ref_weights, ref_norms, ref_length = reference
        score = 0.
        for hyp, ref, hyp_norm, ref_norm in zip(weights, ref_weights, norms, ref_norms):
            if hyp_norm and ref_norm:
                score += sum(min(weight, ref[gram]) * ref[gram]
                             for gram, weight in hyp.items() if gram in ref) / (hyp_norm * ref_norm)
        return 2.5 * exp(-((length - ref_length) ** 2) / 72.) * score

    def advantage(self, image_id, sampled, greedy):
        if sampled == greedy:
            return 0.
        sample = self.vector(sampled)
        baseline = self.vector(greedy)
        refs = [self.vector(tokens) for tokens in self.references[image_id]]
        return sum(self.similarity(sample, ref) - self.similarity(baseline, ref)
                   for ref in refs) / len(refs)
