"""Delay adaptive MTP initialization until a single-letter answer needs more tokens.

Private experiment, batch one, greedy decoding only. Both arms use precisely
the same loop. Only the decision to postpone the first proposal changes.
"""

LETTERS = (32, 33, 34, 35)
EOS = (248044, 248046)


def defer(first, enabled):
    """Do not inspect the request, the task label, a future length or any score."""
    return enabled and first in LETTERS


def schedule(task_index, multiple_choice):
    # The second pair reverses the first. Alternate within each task so
    # that interleaved language versions are not locked to one order.
    pair = ("usual", "later") if task_index % 2 == 0 else ("later", "usual")
    return pair + tuple(reversed(pair)) if multiple_choice else pair


def attach_first(predictor, hidden, ids, first, second, state):
    """Install the one or two outstanding shifted rows for Adaptive.propose."""
    predictor.prime(hidden, ids)
    predictor.tokens[:, :1].copy_(first)
    if second is None:
        return 1
    # The captured state is the output of layer 39, BEFORE final mixing.
    # Both shifted rows are consumed together in the first draft call.
    predictor.h[:, 1:2].copy_(state.view(1, 1, 8192))
    predictor.tokens[:, 1:2].copy_(second)
    return 2


class Sampler:
    """Install only on the exact seven-step private decoder in choice.py."""

    def __init__(self, runner, state, accepted):
        self.runner = runner
        self.state = state
        self.accepted = accepted
        self.enabled = False

    def __call__(self, ids, count, fixed, streamer, output_logits, replay):
        import torch

        r = self.runner
        if (
            fixed
            or streamer is not None
            or replay is not None
            or not output_logits
            or count < 3
        ):
            raise ValueError("Only full-logit greedy requests with a fixed limit")
        r.checked, r.drafted, r.accepted = [], [], []
        self.primed = self.deferred = False
        out, hidden = r._inputs(ids)
        first = token = r._pick(out.logits, False, None)
        self.first = int(first.item())
        result = [self.first]
        scores = [out.logits.clone()]
        if self.first in EOS:
            return result, scores
        r._load(out.cache, ids.size(1))
        del out
        self.deferred = defer(self.first, self.enabled)
        second = None
        if self.deferred:
            logits = r._step(first)
            second = token = r._pick(logits, False, None)
            result.append(int(token.item()))
            scores.append(logits.clone())
            if result[-1] in EOS:
                return result, scores
        p = r.predictor
        self.primed = True
        take = attach_first(p, hidden, ids, first, second, self.state)
        del hidden
        while len(result) < count and result[-1] not in EOS:
            room = count - len(result)
            if room == 1:
                logits = r._step(token)
                result.append(int(r._pick(logits, False, None).item()))
                scores.append(logits.clone())
                break
            guess, drafted = p.propose(take, room, ())
            width = len(guess) + 1
            block = r.blocks[width]
            logits = block.verify(token, guess)
            picks = r._pick(logits, False, None)
            ids_cpu = torch.cat((guess, picks)).flatten().cpu().tolist()
            choices = ids_cpu[width - 1 :]
            take = self.accepted(ids_cpu[: width - 1], choices, False)
            block.commit(r, take)
            r.checked.append(width - 1)
            r.drafted.append(drafted)
            r.accepted.append(take - 1)
            result.extend(choices[:take])
            scores.extend(logits[:take].clone().split(1))
            p.remember(block.features, picks, take)
            token = picks[take - 1 : take]
        return result, scores
