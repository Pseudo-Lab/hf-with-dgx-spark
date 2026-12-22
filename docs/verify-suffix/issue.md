# Preserve the workload suffix when looking up setup and verify methods

I reproduced this on 0.19.1 and 4bba8ae using CPU PyTorch. In a single benchmark class, `benchmark_benchmark_decode` picks `setup_decode` and `verify_decode`. I expected it to pick `setup_benchmark_decode` and `verify_benchmark_decode`. When the class also defines `benchmark_decode`, only one result survives.

## Small CPU example

The following test can run in `kernels/tests/test_cli_benchmark.py` with its existing imports.

```python
def test_preserve_inner_benchmark_prefix(monkeypatch):
    import kernels
    from kernels.benchmark import Benchmark

    monkeypatch.setattr(
        kernels,
        "get_local_kernel",
        lambda path: SimpleNamespace(__name__="probe_abc1234"),
    )
    monkeypatch.setattr(benchmark, "_backend", lambda: CPU())
    calls = []

    class Probe(Benchmark):
        def setup_decode(self):
            calls.append(1)
            self.x = torch.ones(1)

        def setup_benchmark_decode(self):
            calls.append(8)
            self.x = torch.ones(8)

        def benchmark_decode(self):
            self.out = self.x.square()

        benchmark_benchmark_decode = benchmark_decode

        def verify_benchmark_decode(self):
            return self.x * self.x

    results, _ = benchmark.run_benchmark_class(Probe, 2, 1, ".", True, "test")
    assert sorted(calls) == [1, 8]
    assert results["decode"].verified is None
    assert results["benchmark_decode"].verified is True
```

On both revisions `calls` contains two ones. In a separate CLI check I changed the eighth result in the larger method. Because the input had only one element, the change touched no data and the CLI reported success. Renaming the larger workload to `wide_decode` correctly triggered a verification failure.

Would you accept a small PR using `method_name.removeprefix("benchmark_")` in `run_benchmark_class` and adding this regression test? With this change the CLI keeps both results and catches the eighth-element error.

I used OpenAI Codex to help isolate the issue, write the checks, run the experiments and draft this proposal.
