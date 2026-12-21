"""Stream full-length greedy answers with the frozen one-letter deferral rule.

Only the W4 7-step MTP experiment in fresh.py is supported. Each caller
supplies a fresh counter and consumes outputs before the next graph replay.
"""

from policy import EOS, attach_first, defer


class Stream:
    def __init__(self, runner, state, accepted):
        self.runner = runner
        self.state = state
        self.accepted = accepted
        self.enabled = False

    def __call__(self, ids, count, fixed, streamer, output_logits, replay):
        import torch

        if (
            fixed
            or replay is not None
            or count < 3
            or (streamer is None) == (not output_logits)
        ):
            raise ValueError("Use a full logit proof or a streamed greedy response")
        r = self.runner
        r.accepted, r.drafted, r.checked = [], [], []
        self.primed = self.deferred = False
        if streamer is not None:
            streamer.put(ids.cpu())
        out, hidden = r._inputs(ids)
        first = token = r._pick(out.logits, False, None)
        first_cpu = first.cpu().view(1)
        self.first = first_cpu.item()
        result = [self.first]
        saved = [out.logits.clone()] if output_logits else []
        if streamer is not None:
            streamer.put(first_cpu)
        if result[0] not in EOS:
            r._load(out.cache, ids.size(1))
        del out
        second = None
        if result[0] not in EOS and defer(self.first, self.enabled):
            self.deferred = True
            logits = r._step(first)
            second = token = r._pick(logits, False, None)
            item = token.cpu().view(1)
            result.append(item.item())
            if streamer is not None:
                streamer.put(item)
            if output_logits:
                saved.append(logits.clone())
        p = r.predictor
        if result[-1] not in EOS:
            take = attach_first(p, hidden, ids, first, second, self.state)
            self.primed = True
        del hidden
        while len(result) < count and result[-1] not in EOS:
            room = count - len(result)
            if room == 1:
                logits = r._step(token)
                item = r._pick(logits, False, None).cpu().view(1)
                result.append(item.item())
                if streamer is not None:
                    streamer.put(item)
                if output_logits:
                    saved.append(logits.clone())
                break
            guess, drafted = p.propose(take, room, ())
            n = len(guess)
            block = r.blocks[n + 1]
            logits = block.verify(token, guess)
            picks = r._pick(logits, False, None)
            observed = torch.cat((guess, picks)).flatten().cpu()
            chosen = observed[n:]
            values = chosen.tolist()
            take = self.accepted(observed[:n].tolist(), values, False)
            block.commit(r, take)
            r.checked.append(n)
            r.drafted.append(drafted)
            r.accepted.append(take - 1)
            result.extend(values[:take])
            if streamer is not None:
                for piece in chosen[:take].split(1):
                    streamer.put(piece)
            if output_logits:
                saved.extend(logits[:take].clone().split(1))
            p.remember(block.features, picks, take)
            token = picks[take - 1 : take]
        if streamer is not None:
            streamer.end()
        return result, saved
