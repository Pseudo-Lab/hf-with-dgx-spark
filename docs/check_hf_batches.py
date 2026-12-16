"""Check variant boundaries with Kernel Builder's real Rust operation collector.

Reads four validated local builds. Tests use empty files carrying just the
same names and a synthetic stale file. No requests to the Hub are made.
"""

import argparse
import json
import tempfile
from pathlib import Path

from check_hf_snapshot import PACKAGES, VARIANT, require, stage
from check_hf_upload import run

PATCH = Path(__file__).resolve().with_name("kernel-builder-batches.diff")
REVISION = "668d09cb75f62ddd58ee01199b2d058562ac8bd1"
LIMIT = 1000


def interrupted(size, copies):
    """Original and proposed first-commit sizes and split variants.

    Every variant has one deletion followed (in the old global order)
    by size - 1 additions. There are fewer than 1000 deletions.
    """
    require(1 < size <= LIMIT and 0 < copies <= LIMIT, "Invalid test size")
    total = size * copies
    first = min(LIMIT, total)
    done = (first - copies) // (size - 1)
    return (first, copies - done), (min(copies, LIMIT // size) * size, 0)


def matrix(packages, folder):
    staged = stage(packages, folder / "cache")
    cases = []
    for name, (_, root, n) in staged.items():
        names = sorted(p.name for p in (root / "build" / VARIANT).iterdir())
        require(len(names) == n - 2 and "metadata.json" in names, "Incomplete build")
        size = len(names) + 1
        for copies in (1, (1125 + size - 1) // size):
            require(
                copies * size <= 2 * (LIMIT // size) * size,
                "Test uses at most two batches",
            )
            old, new = interrupted(size, copies)
            target = folder / f"case-{len(cases)}"
            for i in range(copies):
                variant = target / f"variant-{i:03d}"
                variant.mkdir(parents=True)
                for file in names:
                    (variant / file).touch()
            cases.append((target.name, copies, size, old, new))
            print(name, len(names), copies, copies * size, old, new, flush=True)
    return cases


def fixture(cases, patched):
    body = r"""
    #[test]
    fn test_local_packages() {
        let work = Path::new(env!("KREW_TEST_DIR"));
        let cases:Vec<(String,usize,usize,(usize,usize),(usize,usize))> =
            serde_json::from_str(r#"CASES"#).unwrap();
        for (name, copies, size, old, new) in cases {
            let root = work.join(name);
            let mut stale = BTreeSet::from(["build/not-selected/keep.py".to_owned()]);
            let variants = (0..copies).map(|i| {
                stale.insert(format!("build/variant-{i:03}/old.py"));
                root.join(format!("variant-{i:03}"))
            }).collect::<Vec<_>>();
            let mut ops = vec![];
            collect_build_commit_ops(&root, &variants, &stale, &mut ops).unwrap();
            assert_eq!(ops.len(), copies*size);
            let (batches,expected) = BATCHES;
            assert_eq!(batches.len(),(copies*size).div_ceil(BUILD_COMMIT_BATCH_SIZE));
            assert_eq!(batches[0].len(),expected.0);
            let mut seen = BTreeSet::new();
            let mut per_variant = BTreeMap::new();
            for (i,batch) in batches.iter().enumerate(){
                assert!(!batch.is_empty() && batch.len()<=BUILD_COMMIT_BATCH_SIZE);
                for op in batch {
                    let path=match op{
                        CommitOperation::Add{path_in_repo,..}=>{
                            assert!(!path_in_repo.ends_with("/old.py"));
                            path_in_repo
                        }
                        CommitOperation::Delete{path_in_repo}=>{
                            assert!(path_in_repo.ends_with("/old.py"));
                            path_in_repo
                        }
                    };
                    assert!(seen.insert(path));
                    let variant=path.split('/').nth(1).unwrap();
                    let counts=per_variant.entry(variant).or_insert([0usize;2]);
                    counts[i]+=1;
                }
            }
            assert_eq!(seen.len(),copies*size);
            assert_eq!(per_variant.len(),copies);
            assert!(per_variant.values().all(|v| v[0]+v[1]==size));
            assert_eq!(per_variant.values().filter(|v| v[0]>0 && v[1]>0).count(), expected.1);
        }
    }
"""
    build = (
        "(commit_batches(ops).unwrap(),new)"
        if patched
        else "(ops.chunks(BUILD_COMMIT_BATCH_SIZE).map(|v|v.to_vec()).collect::<Vec<_>>(),old)"
    )
    ignore = "old" if patched else "new"
    return (
        body.replace("BATCHES", build)
        .replace("CASES", json.dumps(cases))
        .replace(
            "let root = work.join(name);",
            f"let _ = {ignore}; let root = work.join(name);",
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--packages", type=Path, default=PACKAGES)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        run(
            args.archive,
            matrix(args.packages, folder),
            folder,
            patch=PATCH,
            make_fixture=fixture,
            revision=REVISION,
        )
