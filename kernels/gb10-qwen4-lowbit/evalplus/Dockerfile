FROM python@sha256:a93403c4fd8e43601a951c290dba6df5af7f8f2da55e3a0267813b32d4826f38
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
RUN python -m pip install --only-binary=:all: numpy==1.26.4 pandas==2.2.3 pyarrow==19.0.1 psutil==6.1.1 tree-sitter==0.23.2 tree-sitter-python==0.23.6 tqdm==4.67.1 termcolor==2.5.0 appdirs==1.4.4 datasets==3.6.0 && python -m pip install wget==3.2 tempdir==0.7.1
RUN echo 'evalplus==0.3.1 --hash=sha256:cd601debb67419113d10ac5c3317689d847f27de5d8cf3837975f3cab571b75d' | python -m pip install --only-binary=:all: --no-deps --require-hashes -r /dev/stdin
RUN python -I -B -c "from evalplus.eval import untrusted_check; from evalplus.sanitize import sanitize; from evalplus.gen.util import trusted_exec"
# Match evalplus/evalplus@26d6d00bb1fd0fa37f39c99d5290da67891d1c5e for the polynomial oracle.
RUN python -I -B -c 'import pathlib,hashlib,evalplus.eval as m; p=pathlib.Path(m.__file__); s=p.read_text(); needle="assert abs(_poly(*inp, out)) <= atol"; assert s.count(needle)==1; b=s.replace(needle, needle+"\n                            details[i] = True\n                            progress.value += 1").encode(); assert hashlib.sha256(b).hexdigest()=="905bef8d559bfd955780b670c93a76f5b7a4a09b2a521170ff67de15d389ff96"; p.write_bytes(b)'
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python","-I","-B","-"]
