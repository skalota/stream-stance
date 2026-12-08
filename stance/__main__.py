"""Run a pipeline stage.

  python -m stance manifest                 list VODs, detect languages, estimate dates
  python -m stance chunks --top 300         collect political chunks per streamer
  python -m stance score [--gate] [--limit N] [--dry-run]
  python -m stance profile                  per-streamer profiles -> data/profiles.csv
"""

from __future__ import annotations

import argparse
import logging

from .pipeline import BASE_URL, Paths, build_manifest, collect_chunks, score_chunks, write_profiles


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["manifest", "chunks", "score", "profile"])
    p.add_argument("--data", default="data")
    p.add_argument("--streamers", nargs="*", help="chunks: these streamers (default: all English)")
    p.add_argument("--top", type=int, help="chunks: only the first N English streamers")
    p.add_argument("--target", type=int, default=50, help="chunks: political chunks per streamer")
    p.add_argument("--limit", type=int, help="score: at most N chunks this run")
    p.add_argument("--gate", action="store_true", help="score: cheap model filters chunks first")
    p.add_argument("--dry-run", action="store_true", help="score: count what would be scored, call nothing")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = Paths(args.data)

    if args.stage == "manifest":
        from .source import TranscriptSource
        build_manifest(TranscriptSource(BASE_URL), paths)
    elif args.stage == "chunks":
        import pandas as pd
        from .source import TranscriptSource
        manifest = pd.read_parquet(paths.manifest)
        streamers = args.streamers or sorted(manifest.loc[manifest["lang"] == "en", "streamer"].unique())
        collect_chunks(TranscriptSource(BASE_URL), paths, streamers[: args.top], target=args.target)
    elif args.stage == "score":
        scorer = None
        if not args.dry_run:
            from .llm import StanceScorer
            scorer = StanceScorer()
        score_chunks(scorer, paths, limit=args.limit, use_gate=args.gate, dry_run=args.dry_run)
    else:
        print(write_profiles(paths).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
