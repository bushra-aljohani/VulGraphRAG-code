"""
Detector Agent — MAF-V (Multi-Agent Framework for Vulnerability Detection)
==========================================================================
Baseline DeepSeek binary classifier. No RAG, no fine-tuning.

Reads pending rows from eval_detector_results (WHERE detector_pred IS NULL
AND error IS NULL), calls the DeepSeek API, and writes results back.

Usage
-----
    python detector.py                        # run all pending
    python detector.py --limit 50            # test on 50 samples
    python detector.py --retry-errors        # also reprocess errored rows
    python detector.py --run-id my-run-01    # explicit run ID
"""

import argparse
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_ID     = "deepseek-chat"
DEEPSEEK_URL = "https://api.deepseek.com"
DB_PATH      = Path(__file__).resolve().parents[2] / "datasets.db"

SYSTEM_PROMPT = (
    "You are a security code analysis model. "
    "Analyze the provided code for security vulnerabilities. "
    "Respond with ONLY a JSON object in this exact format, no other text:\n"
    '{"label": <0 or 1>, "confidence": <float between 0.0 and 1.0>}\n'
    "Where label=1 means vulnerable and label=0 means safe. "
    "confidence reflects how certain you are in your decision."
)

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("detector")


# ── Agent ─────────────────────────────────────────────────────────────────────

class DetectorAgent:
    """
    Baseline detector: sends each code snippet to DeepSeek and stores
    the binary prediction, self-reported confidence, and the full API response.
    """

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        model_id: str = MODEL_ID,
        batch_size: int = 50,
        log_every: int = 100,
    ):
        api_key = os.getenv("DEEPSEEK_KEY")
        if not api_key:
            raise EnvironmentError("DEEPSEEK_KEY not found — check your .env file.")

        self.client     = OpenAI(api_key=api_key, base_url=DEEPSEEK_URL)
        self.db_path    = Path(db_path)
        self.model_id   = model_id
        self.batch_size = batch_size   # reserved for future async batching
        self.log_every  = log_every

    # ── DB helpers ────────────────────────────────────────────────────────────

    def _fetch_pending(
        self, conn: sqlite3.Connection, retry_errors: bool
    ) -> list[tuple[int, str]]:
        """Return (sample_id, code) rows that still need a prediction."""
        if retry_errors:
            sql = (
                "SELECT sample_id, code FROM eval_detector_results "
                "WHERE detector_pred IS NULL"
            )
        else:
            sql = (
                "SELECT sample_id, code FROM eval_detector_results "
                "WHERE detector_pred IS NULL AND error IS NULL"
            )
        return conn.execute(sql).fetchall()

    def _save(
        self,
        conn: sqlite3.Connection,
        sample_id: int,
        result: dict,
        run_id: str,
    ) -> None:
        conn.execute(
            """
            UPDATE eval_detector_results SET
                detector_pred  = :detector_pred,
                detector_conf  = :detector_conf,
                p_vuln         = :p_vuln,
                p_safe         = :p_safe,
                threshold_case = :threshold_case,
                raw_response   = :raw_response,
                model_id       = :model_id,
                latency_ms     = :latency_ms,
                error          = :error,
                run_id         = :run_id,
                updated_at     = :updated_at
            WHERE sample_id = :sample_id
            """,
            {
                **result,
                "run_id":     run_id,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sample_id":  sample_id,
            },
        )
        conn.commit()

    # ── API call ──────────────────────────────────────────────────────────────

    def _call_api(self, code: str) -> dict:
        """
        Call DeepSeek and parse the JSON response for label + confidence.

        Returns a dict with all columns to be written to the DB.
        Never raises — any exception is captured in the 'error' field.
        """
        t0 = time.monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": f"<code>\n{code}\n</code>"},
                ],
                temperature=0,
                max_tokens=50,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)

            raw_text = response.choices[0].message.content.strip()

            # ── Parse JSON from response ──────────────────────────────────
            # Strip markdown code fences if present, then parse.
            clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw_text).strip()
            parsed = json.loads(clean)

            pred       = int(parsed["label"])
            confidence = float(parsed["confidence"])
            confidence = max(0.0, min(1.0, confidence))  # clamp to [0, 1]

            # p_vuln / p_safe derived from the model's stated confidence
            p_vuln = confidence if pred == 1 else round(1.0 - confidence, 6)
            p_safe = confidence if pred == 0 else round(1.0 - confidence, 6)

            threshold_case = "vulnerable" if pred == 1 else "safe"

            # ── Serialize full API response ───────────────────────────────
            raw_response = json.dumps(response.model_dump(), default=str)

            return {
                "detector_pred":  pred,
                "detector_conf":  confidence,
                "p_vuln":         p_vuln,
                "p_safe":         p_safe,
                "threshold_case": threshold_case,
                "raw_response":   raw_response,
                "model_id":       self.model_id,
                "latency_ms":     latency_ms,
                "error":          None,
            }

        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            log.warning("API error for sample: %s", exc)
            return {
                "detector_pred":  None,
                "detector_conf":  None,
                "p_vuln":         None,
                "p_safe":         None,
                "threshold_case": None,
                "raw_response":   None,
                "model_id":       self.model_id,
                "latency_ms":     latency_ms,
                "error":          str(exc),
            }

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(
        self,
        run_id: str | None = None,
        limit: int | None = None,
        retry_errors: bool = False,
    ) -> dict:
        """
        Process all pending samples and write results to the DB.

        Args:
            run_id:        Identifier for this run (auto-generated UUID if None).
            limit:         Process at most this many samples (useful for testing).
            retry_errors:  If True, also reprocess rows that previously errored.

        Returns:
            Summary dict: {run_id, processed, errors, total}
        """
        run_id = run_id or str(uuid.uuid4())

        log.info("=" * 60)
        log.info("MAF-V Detector Agent")
        log.info("  run_id : %s", run_id)
        log.info("  model  : %s", self.model_id)
        log.info("  db     : %s", self.db_path)
        log.info("=" * 60)

        conn = sqlite3.connect(self.db_path)
        try:
            rows = self._fetch_pending(conn, retry_errors)
            if limit:
                rows = rows[:limit]

            total = len(rows)
            log.info("Pending samples: %d", total)

            if total == 0:
                log.info("Nothing to process. Exiting.")
                return {"run_id": run_id, "processed": 0, "errors": 0, "total": 0}

            processed = 0
            errors    = 0

            for i, (sample_id, code) in enumerate(rows, 1):
                result = self._call_api(code)
                self._save(conn, sample_id, result, run_id)

                if result["error"]:
                    errors += 1
                else:
                    processed += 1

                if i % self.log_every == 0 or i == total:
                    log.info(
                        "Progress %d/%d (%.1f%%)  ok=%d  err=%d",
                        i, total, i / total * 100, processed, errors,
                    )

        finally:
            conn.close()

        log.info("=" * 60)
        log.info("Done.  processed=%d  errors=%d  run_id=%s", processed, errors, run_id)
        log.info("=" * 60)

        return {"run_id": run_id, "processed": processed, "errors": errors, "total": total}


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MAF-V Detector Agent — GPT-4o-mini baseline classifier"
    )
    parser.add_argument(
        "--db-path",
        default=str(DB_PATH),
        help=f"Path to datasets.db (default: {DB_PATH})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        metavar="N",
        help="Reserved for future async batching (default: 50)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        metavar="N",
        help="Log a progress line every N samples (default: 100)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit run identifier; auto-generated UUID if omitted",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Stop after N samples — useful for smoke-testing",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Reprocess rows that previously saved an error",
    )
    args = parser.parse_args()

    agent = DetectorAgent(
        db_path=args.db_path,
        batch_size=args.batch_size,
        log_every=args.log_every,
    )
    agent.run(
        run_id=args.run_id,
        limit=args.limit,
        retry_errors=args.retry_errors,
    )


if __name__ == "__main__":
    main()
