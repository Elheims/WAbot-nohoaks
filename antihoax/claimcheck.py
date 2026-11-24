"""Same-claim check: does the message actually assert the claim that was fact-checked?

Similarity search finds the right fact-check, but it can't tell
  "Parkir mobil di Jakarta jadi Rp60.000" (the hoax, retold)    from
  "Tarif parkir motor di Jakarta tetap Rp2.000" (same topic, true).
Natural-language inference (NLI) can: given a premise and a hypothesis it
says whether the premise entails the hypothesis, contradicts it, or neither.
Here the premise is the user's message and the hypothesis is the claim the
fact-check debunked (its title), so "entailment" means "this message makes
that claim".

Both directions are checked and the stronger one counts: a short retelling
("honda cabut dari indonesia") is often only recognisable as the same claim
from the claim's side, a long forward that contains the claim from the
message's side.

Model: mDeBERTa-v3-base trained on 2.7M NLI pairs in 27 languages including
Indonesian, run locally as ONNX (onnxruntime + tokenizers, which fastembed
already installs). Full precision on purpose: the int8 version blurred
paraphrase vs same-topic pairs (0.33-0.81 vs 0.09-0.28 "same") where fp32
separates them cleanly (0.85-1.00 vs 0.01-0.11). Downloaded to
data/models/nli on first use (~1.1 GB). Messages never leave the server.
"""
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ONNX_FILE = "onnx/model.onnx"
MODEL_DIR = Path("data/models/nli")
# Titles that state the correction rather than the claim ("Ini Bukan ...", "Tidak Ada ...")
CORRECTION_TITLE_RE = re.compile(r"\b(bukan|tidak|tak|belum|keliru|palsu|bohong)\b", re.I)


@dataclass
class ClaimCheck:
    entailment: float     # message asserts the fact-checked claim
    contradiction: float  # message says the opposite (often agrees with the debunk)
    neutral: float

    @property
    def summary(self) -> str:
        return f"same {self.entailment:.0%} / opposite {self.contradiction:.0%}"


class NliChecker:
    _lock = threading.Lock()

    def __init__(self, model: str = NLI_MODEL, onnx_file: str = ONNX_FILE):
        self.model, self.onnx_file = model, onnx_file
        self._session = None

    def _load(self):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        files = {f: hf_hub_download(self.model, f, cache_dir=str(MODEL_DIR))
                 for f in ("config.json", "tokenizer.json", self.onnx_file)}
        self._tokenizer = Tokenizer.from_file(files["tokenizer.json"])
        self._tokenizer.enable_truncation(max_length=320)
        id2label = json.loads(Path(files["config.json"]).read_text(encoding="utf-8"))["id2label"]
        self._labels = [id2label[str(i)].lower() for i in range(len(id2label))]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(files[self.onnx_file], opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        with self._lock:
            if self._session is None:
                self._load()
        enc = self._tokenizer.encode(premise, hypothesis)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        logits = self._session.run(None, feed)[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return dict(zip(self._labels, map(float, p)))

    def _against(self, message: str, claim: str) -> tuple[float, float]:
        fwd = self.probs(message, claim)
        bwd = self.probs(claim, message)
        return (max(fwd.get("entailment", 0.0), bwd.get("entailment", 0.0)),
                max(fwd.get("contradiction", 0.0), bwd.get("contradiction", 0.0)))

    def check(self, message: str, fact_check: dict) -> ClaimCheck:
        """Compare with the title and, when the article quotes the viral text, with
        that too: "same" counts if either matches, "opposite" only if both disagree.
        Newsroom titles are sometimes the correction instead of the claim ("Video Ini
        Bukan Penangkapan Nusron Wahid"); the model reads those badly, even calling an
        unrelated "Nusron melantik pejabat" the same claim (0.73). For such titles only
        the quoted viral text is used."""
        from antihoax.matching import claim_texts
        title, quote = claim_texts(fact_check)
        has_quote = bool(quote) and quote != title and len(quote) >= 20
        if has_quote and CORRECTION_TITLE_RE.search(title):
            claims = [quote]
        else:
            claims = [title] + ([quote] if has_quote else [])
        results = [self._against(message, c) for c in claims]
        same = max(r[0] for r in results)
        opposite = min(r[1] for r in results)
        return ClaimCheck(same, opposite, max(0.0, 1.0 - same - opposite))
